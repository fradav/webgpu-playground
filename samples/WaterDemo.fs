module WaterDemo

// Waterfall demo on top of Fable.Browser.WebGPU.
// Physics runs entirely in a WGSL compute shader (ping-ponged storage buffers);
// rendering uses two triangle-strip pipelines (pool surface + instanced
// velocity-stretched particle billboards) with Blinn-Phong specular + fresnel.

open System
open System.Threading.Tasks
open Fable.Core
open Fable.Core.JS
open Fable.Core.JsInterop
open Browser
open Browser.Types
// Browser.Types defines JS-global values (Array, Math, JSON...) that shadow
// F#'s Array module, so re-open the F# namespace last.
open Microsoft.FSharp.Collections

// ---------------------------------------------------------------------------
// Scene constants
// ---------------------------------------------------------------------------

/// Buffer capacity. The GUI simulates/draws any multiple of 64 up to this.
let maxParticleCount = 96000
/// Light-GPU default; the slider can raise it to the buffer capacity.
let defaultParticleCount = 32768
let strideFloats = 8 // pos3 vel3 seed life
let poolY = -2.2
let emitTop = 2.7
let emitHalfW = 0.55
let emitHalfZ = 0.08

// ---------------------------------------------------------------------------
// lil-gui binding. No Fable binding exists upstream, so this is the minimal
// surface we need: construct, add slider/toggle, name, folder.
// ---------------------------------------------------------------------------

[<Import("default", "lil-gui")>]
let private LilGui : obj = jsNative

[<Emit("new $0({ title: $1 })")>]
let private makeGui (cls: obj) (title: string) : obj = jsNative

[<Emit("$0.add($1, $2)")>]
let private addToggle (gui: obj) (target: obj) (prop: string) : obj = jsNative

[<Emit("$0.add($1, $2, $3, $4, $5)")>]
let private addSlider (gui: obj) (target: obj) (prop: string) (mn: float) (mx: float) (step: float) : obj = jsNative

[<Emit("$0.addFolder($1)")>]
let private addFolder (gui: obj) (name: string) : obj = jsNative

// label first so it composes with piping: ctrl |> named "distance"
[<Emit("$1.name($0)")>]
let private named (label: string) (ctrl: obj) : obj = jsNative

[<Emit("$0.close()")>]
let private collapse (folder: obj) : unit = jsNative

[<Emit("$0.updateDisplay()")>]
let private updateDisplay (ctrl: obj) : unit = jsNative

// Browser bindings here are minimal: no window.performance, no Element.style.
[<Emit("performance.now() * 0.001")>]
let private wallNow () : float = jsNative

[<Emit("$0.style.cursor = $1")>]
let private setCursor (el: obj) (c: string) : unit = jsNative

/// Build the lil-gui panel wired to a plain parameter object. Kept outside the
/// init task so a panel failure can never abort rendering. Returns the camera
/// controllers so mouse/keyboard navigation can refresh their displayed values.
let private buildPanel (p: obj) : obj[] =
    try
        let gui = makeGui LilGui "waterfall"
        addToggle gui p "paused" |> named "pause" |> ignore
        addSlider gui p "speed" 0.0 3.0 0.01 |> named "time scale" |> ignore
        addSlider gui p "wind" 0.0 8.0 0.1 |> ignore
        addSlider gui p "light" 0.0 3.0 0.01 |> ignore
        addSlider gui p "particles" 8192. (float maxParticleCount) 4096. |> named "particles" |> ignore
        let cam = addFolder gui "camera"
        let cDist = addSlider cam p "radius" 3.0 24.0 0.1 |> named "distance"
        let cPitch = addSlider cam p "pitch" -5.0 75.0 0.5 |> named "pitch"
        let cTgt = addSlider cam p "height" -2.0 4.0 0.05 |> named "look at Y"
        let cFov = addSlider cam p "fov" 25.0 80.0 1.0
        addSlider cam p "orbit" 0.0 3.0 0.01 |> named "auto orbit" |> ignore
        collapse cam
        [| cDist; cPitch; cTgt; cFov |]
    with ex ->
        console.warn ("control panel unavailable: " + string ex)
        [||]

// ---------------------------------------------------------------------------
// WGSL: compute physics
// ---------------------------------------------------------------------------

let computeWGSL = """
struct Sim {
  time : f32,
  dt : f32,
  count : f32,
  poolY : f32,
  gravity : vec3f,
  windAmp : f32,
  emitTop : f32,
  emitHalfW : f32,
  emitHalfZ : f32,
  pad : f32,
};
struct Particle { pos : vec3f, vel : vec3f, misc : vec2f };

@group(0) @binding(0) var<storage, read> src : array<Particle>;
@group(0) @binding(1) var<storage, read_write> dst : array<Particle>;
@group(0) @binding(2) var<uniform> sim : Sim;

fn hash(k : f32, salt : f32) -> f32 {
  let x = sin(k * 12.9898 + salt * 78.233 + sim.time * 1.618) * 43758.5453;
  return x - floor(x);
}
// Static 2-D value noise: coherent spatial structure (unlike per-particle
// randomness, which averages into circles).
fn h21c(ij : vec2f) -> f32 {
  let x = sin(ij.x * 127.1 + ij.y * 311.7) * 43758.5453;
  return x - floor(x);
}
fn n2(p : vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let w = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21c(i), h21c(i + vec2f(1.0, 0.0)), w.x),
             mix(h21c(i + vec2f(0.0, 1.0)), h21c(i + vec2f(1.0, 1.0)), w.x),
             w.y);
}
// Swirling current the foam is advected by. High spatial frequency on
// purpose: a smooth field (period ~1 unit) drags bubbles into long coherent
// filaments that read as white snakes. Short eddies chop them into patches.
fn flow2(p : vec2f, t : f32) -> vec2f {
  let a = n2(p * 1.9 + vec2f(t * 0.21, -t * 0.13)) * 12.5664
        + 2.6 * n2(p * 3.7 - vec2f(t * 0.17, t * 0.11));
  let s = 0.20 + 0.30 * n2(p * 3.1 - vec2f(t * 0.18, t * 0.10));
  return vec2f(cos(a), sin(a)) * s;
}

@compute @workgroup_size(64)
fn simStep(@builtin(global_invocation_id) gid : vec3u) {
  let i = gid.x;
  if (i >= u32(sim.count)) { return; }
  var p = src[i];
  let seed = p.misc.x;
  let ph = seed * 6.2831;
  // Species from seed bits: <0.55 fast core streaks, <0.85 flying droplets,
  // else buoyant mist. Each gets its own drag/turbulence/buoyancy so sizes,
  // speeds and trajectories differ the way real spray does.
  let sp = fract(seed * 17.13 + 0.37);
  var v = p.vel;
  var pos = p.pos;
  let floating = p.misc.y < 0.0 || (pos.y <= sim.poolY + 0.08 && v.y > -0.35 && v.y < 0.35);
  if (floating) {
    // Surface foam with momentum: the outward push from the impact decays,
    // so each bubble stops at its own radius and the foam margin is ragged,
    // not a prescribed expanding ring.
    p.misc.y = min(p.misc.y, -0.35);
    // Sample the current at a per-particle offset in the noise domain. Bubbles
    // then see *different* swirls and cannot align onto shared streamlines —
    // a common field is exactly what draws long white filaments.
    let off2 = vec2f(fract(seed * 41.3), fract(seed * 67.9)) * 5.0;
    let cur = flow2(pos.xz + off2, sim.time) + vec2f(sim.windAmp * 0.07, 0.0);
    let kk = min(1.0, sim.dt * (0.5 + 0.8 * fract(seed * 29.3)));
    v.x = v.x + (cur.x - v.x) * kk;
    v.z = v.z + (cur.y - v.z) * kk;
    // Random walk: surface foam diffuses, it does not ride rails.
    v.x = v.x + (fract(sin(seed * 71.3 + sim.time * 3.1) * 437.5) - 0.5) * 0.55 * sim.dt;
    v.z = v.z + (fract(sin(seed * 53.7 + sim.time * 2.7) * 811.3) - 0.5) * 0.55 * sim.dt;
    v.y = 0.0;
    pos = pos + v * sim.dt;
    pos.y = sim.poolY + 0.015 + 0.02 * sin(sim.time * 5.0 + seed * 40.0);
    // Short-lived foam: a filament needs seconds of coherent drift to form.
    p.misc.y = p.misc.y + sim.dt * (0.90 + 0.40 * fract(seed * 13.7)
                                  + 0.50 * n2(pos.xz * 0.7 - 4.0)
                                  + 0.90 * smoothstep(0.9, 3.2, length(pos.xz)));
    if (p.misc.y >= 0.0 || length(pos.xz) > 4.6) {
      p.misc.y = 1.0 + fract(seed * 3.71) * 1.2;
      pos = vec3f((fract(seed * 5.11) * 2.0 - 1.0) * sim.emitHalfW,
                  sim.emitTop - fract(seed * 9.31) * 0.3,
                  (fract(seed * 7.71) * 2.0 - 1.0) * sim.emitHalfZ);
      v = vec3f(0.0, -3.0, 0.0);
    }
    p.pos = pos;
    p.vel = v;
    dst[i] = p;
    return;
  }
  var gFac = 1.0;
  var dragK = 1.6;
  var turbAmp = 0.5;
  if (sp < 0.55) {
    gFac = 1.0;  dragK = 0.35; turbAmp = 0.45;   // dense core water: ballistic
  } else if (sp < 0.85) {
    gFac = 1.0;  dragK = 1.30; turbAmp = 1.50;   // droplets: thrown wide
  } else {
    gFac = 0.72; dragK = 3.40; turbAmp = 2.80;   // mist: low terminal velocity
  }
  v = v + sim.gravity * sim.dt * gFac;
  let gust = sim.windAmp * sin(sim.time * 0.7 + pos.y * 1.8);
  v.x = v.x + (gust * 1.0 + sin(sim.time * 3.1 + pos.y * 6.0 + ph) * turbAmp) * sim.dt;
  v.z = v.z + (gust * 0.35 + cos(sim.time * 2.3 - pos.y * 5.0 + ph * 1.7) * turbAmp * 0.7) * sim.dt;
  if (sp >= 0.85 && pos.y < sim.poolY + 1.2) {
    v.y = v.y + 1.5 * sim.dt; // mist lingers and rises in the impact cloud
  }
  let drag = max(0.0, 1.0 - sim.dt * dragK);
  v.x = v.x * drag;
  v.z = v.z * drag;
  pos = pos + v * sim.dt;
  if (pos.y <= sim.poolY && v.y < 0.0) {
    let energy = -v.y;
    let ra = hash(seed, 5.0);
    let foamChance = select(select(0.14, 0.30, sp >= 0.55), 0.50, sp >= 0.85);
    if (ra < foamChance) {
      // Impact converts this particle into floating foam with a per-particle
      // outward kick: stopping radius varies with energy and seed, so the
      // foam border never resolves to a circle.
      p.misc.y = -(0.6 + ra * 1.1);
      pos.y = sim.poolY + 0.02;
      let a2 = hash(seed, 13.0) * 6.2831;
      let dvec = vec2f(cos(a2), sin(a2));
      // Reach keyed to DIRECTION through the static noise field: particles
      // heading the same way stop in the same places, forming tongues with
      // ragged coherent margins instead of a circular envelope.
      let dirN = n2(dvec * 2.3 + vec2f(3.7, -1.9));
      let push = energy * (0.05 + 0.26 * hash(seed, 17.0)) * (0.30 + 1.50 * dirN);
      v.x = v.x * 0.25 + dvec.x * push;
      v.z = v.z * 0.25 + dvec.y * push;
      v.y = 0.0;
    } else {
      // Crown splash: convert downward energy into an upward + lateral burst.
      v.y = energy * 0.45;
      let a = hash(seed, 7.0) * 6.2831;
      let bsp = energy * 0.55 * hash(seed, 11.0);
      v.x = v.x + cos(a) * bsp;
      v.z = v.z + sin(a) * bsp;
      pos.y = sim.poolY + 0.002;
      p.misc.y = min(p.misc.y, 0.85);
    }
  }
  p.misc.y = p.misc.y - sim.dt * (0.30 + max(0.0, -v.y) * 0.012);
  if (p.misc.y <= 0.0 || pos.y < sim.poolY - 3.0 || pos.y > sim.emitTop + 8.0) {
    let r1 = hash(seed, 1.0);
    let r2 = hash(seed, 2.0);
    let r3 = hash(seed, 3.0);
    let r4 = hash(seed, 4.0);
    if (sp < 0.55) {
      // Core: tight re-feed from the lip, fast and nearly straight down.
      pos = vec3f((r1 * 2.0 - 1.0) * sim.emitHalfW * 0.85,
                  sim.emitTop - r2 * 0.20,
                  (r2 * 2.0 - 1.0) * sim.emitHalfZ);
      v = vec3f((r1 - 0.5) * 0.35, -2.4 - r3 * 1.8, (r2 - 0.5) * 0.30);
      p.misc.y = 1.2 + r4 * 1.4;
    } else if (sp < 0.85) {
      // Droplets: wider lip, lobed outward with real sideways velocity.
      pos = vec3f((r1 * 2.0 - 1.0) * sim.emitHalfW * 1.15,
                  sim.emitTop - r2 * 0.50,
                  (r3 * 2.0 - 1.0) * sim.emitHalfZ * 2.0);
      v = vec3f((r1 - 0.5) * 2.2, -1.0 - r3 * 1.8, (r3 - 0.5) * 2.2);
      p.misc.y = 1.4 + r4 * 1.8;
    } else {
      // Mist: respawns inside the impact cloud, not at the lip.
      pos = vec3f((r1 * 2.0 - 1.0) * 1.35,
                  sim.poolY + r2 * 0.35,
                  (r2 * 2.0 - 1.0) * 1.15);
      v = vec3f((r1 - 0.5) * 0.9, 0.4 + r3 * 1.1, (r3 - 0.5) * 0.9);
      p.misc.y = 1.0 + r4 * 1.4;
    }
    p.misc.x = fract(sin(seed * 91.7 + r4 * 47.3 + sim.time) * 1234.5);
  }
  p.pos = pos;
  p.vel = v;
  dst[i] = p;
}
"""

// ---------------------------------------------------------------------------
// WGSL: shared render uniforms (particles pipeline)
// ---------------------------------------------------------------------------

// Render uniform layout (44 floats = 176 bytes):
//   view mat4x4f @0..15 | proj mat4x4f @16..31 | camPos @32..34
//   time @35, wind @36, pad0 @37, pad1 @38, pad2 @39
//   lightView @40..42, lightPow @43
let renderUniformsWGSL = """
struct U {
  view : mat4x4f,
  proj : mat4x4f,
  camPos : vec3f,
  time : f32,
  wind : f32,
  pad0 : f32,
  pad1 : f32,
  pad2 : f32,
  lightView : vec3f,
  lightPow : f32,
};
"""

let particleWGSL = renderUniformsWGSL + """
struct Particle { pos : vec3f, vel : vec3f, misc : vec2f };
@group(0) @binding(0) var<uniform> u : U;
@group(0) @binding(1) var<storage, read> particles : array<Particle>;

struct VSOut {
  @builtin(position) clip : vec4f,
  @location(0) local : vec2f,
  @location(1) stretch : f32,
  @location(2) life : f32,
  @location(3) viewPos : vec3f,
  @location(4) kind : f32,
  @location(5) jitter : f32,
  @location(6) fade : f32,
};

@vertex
fn vs_main(@location(0) quad : vec2f, @builtin(instance_index) idx : u32) -> VSOut {
  var out : VSOut;
  let p = particles[idx];
  let seed = p.misc.x;
  let sp = fract(seed * 17.13 + 0.37);
  let floating = p.misc.y < 0.0;
  let t = fract(seed * 7.31);
  // Heavy-tailed size distribution per species: mostly fine spray, few big
  // blobs — uniform sizes are what read as "bricks".
  var size = 0.010 + pow(t, 3.0) * 0.024;
  var minStretch = 1.0;
  var maxStretch = 9.0;
  var kind = 0.0;
  if (floating) {
    // Foam bubbles are small: large quads overlap into solid white ribbons.
    size = 0.018 + t * 0.055;  maxStretch = 1.7; kind = 3.0;
  } else if (sp >= 0.85) {
    size = 0.09 + t * 0.14;  maxStretch = 1.0; kind = 2.0;
  } else if (sp >= 0.55) {
    // Droplets: small, heavy-tailed, never fully round while moving.
    size = 0.010 + pow(t, 4.0) * 0.030;  minStretch = 2.0;  maxStretch = 7.0;  kind = 1.0;
  } else {
    // Core: fine threads, forced elongation — falling water is streaks,
    // not spherical beads (spheres + specular read as hail).
    size = 0.006 + pow(t, 4.0) * 0.020;  minStretch = 3.5;  maxStretch = 11.0;  kind = 0.0;
  }
  let speed = length(p.vel);
  var vp = u.view * vec4f(p.pos, 1.0);
  let vv = (u.view * vec4f(p.vel, 0.0)).xyz;
  var dir = vv.xy;
  if (dot(dir, dir) < 1e-8) { dir = vec2f(0.0, -1.0); }
  dir = normalize(dir);
  let perp = vec2f(-dir.y, dir.x);
  let stretch = clamp(1.0 + speed * 0.55, minStretch, maxStretch);
  let off = perp * ((quad.x - 0.5) * size * 2.0)
          + dir * ((quad.y - 0.5) * size * 2.0 * stretch);
  vp = vp + vec4f(off.x, off.y, 0.0, 0.0);
  out.clip = u.proj * vp;
  out.local = (quad - vec2f(0.5)) * 2.0;
  out.stretch = stretch;
  out.life = p.misc.y;
  out.viewPos = vp.xyz;
  out.kind = kind;
  out.jitter = fract(seed * 5.71);
  // Drifting foam fades with distance from the impact: dense white near the
  // plunge, scattered specks further out.
  out.fade = 1.0 - smoothstep(1.0, 3.4, length(p.pos.xz));
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  let q = vec2f(in.local.x, in.local.y / max(in.stretch, 1.0001));
  let r2 = dot(q, q);
  if (r2 > 1.0) { discard; }
  let lf = clamp(abs(in.life) / 0.6, 0.0, 1.0);
  let jit = in.jitter;
  let V = normalize(-in.viewPos);
  let deep = vec3f(0.020, 0.150, 0.290);
  let sky = vec3f(0.45, 0.62, 0.85);
  let white = vec3f(0.92, 0.96, 1.0);
  var col : vec3f;
  var alpha : f32;
  if (in.kind > 2.5) {
    // Foam patch: soft matte white, thins as it dissolves.
    col = vec3f(0.72, 0.82, 0.90);
    alpha = 0.085 * (1.0 - smoothstep(0.35, 1.0, r2)) * min(1.0, lf * 2.0) * in.fade;
  } else if (in.kind > 1.5) {
    // Mist: broad gaussian wisp, no specular.
    col = mix(sky, white, 0.25);
    alpha = 0.06 * exp(-r2 * 2.3) * lf;
  } else {
    let n = normalize(vec3f(q.x, q.y, sqrt(max(1.0 - r2, 0.0)) + 0.12));
    let L = normalize(u.lightView);
    let H = normalize(L + V);
    let shininess = select(90.0, 160.0, in.kind > 0.5);
    let spec = pow(max(dot(n, H), 0.0), shininess) * u.lightPow;
    let fres = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    if (in.kind > 0.5) {
      // Droplet: mostly water-colored, faint highlight — no marble sheen.
      col = mix(deep, sky, 0.25 + fres * 0.55) + vec3f(1.0, 0.98, 0.94) * spec * 0.7;
      alpha = (0.12 + fres * 0.30 + spec * 0.45) * (1.0 - smoothstep(0.55, 1.0, r2)) * lf
            * (0.55 + 0.85 * jit);
    } else {
      // Core thread: translucent water tinted per particle; density comes
      // from 96k overlaps, so each thread stays faint and non-uniform.
      let tint = mix(deep, vec3f(0.05, 0.22, 0.30), jit);
      col = mix(tint, white, 0.22 + fres * 0.15) + vec3f(1.0) * spec * 0.5;
      alpha = (0.13 + fres * 0.12 + spec * 0.25) * (1.0 - smoothstep(0.45, 1.0, r2)) * lf
            * (0.55 + 0.90 * jit);
    }
  }
  return vec4f(col * alpha, alpha); // premultiplied: pipeline blends additively
}
"""

// ---------------------------------------------------------------------------
// WGSL: pool surface with animated ripple normals + specular + fall glow
// ---------------------------------------------------------------------------

let poolWGSL = renderUniformsWGSL + """
@group(0) @binding(0) var<uniform> u : U;

fn h21(p : vec2f) -> f32 {
  let q = fract(p * vec2f(269.5, 183.3));
  return fract((q.x + q.y) * q.x * q.y * 43758.5453);
}
fn vnoise(p : vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let w2 = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(h21(i), h21(i + vec2f(1.0, 0.0)), w2.x),
    mix(h21(i + vec2f(0.0, 1.0)), h21(i + vec2f(1.0, 1.0)), w2.x),
    w2.y);
}

struct PVSOut {
  @builtin(position) clip : vec4f,
  @location(0) world : vec3f,
};

@vertex
fn vs_main(@location(0) xz : vec2f) -> PVSOut {
  var out : PVSOut;
  let w = vec3f(xz.x, -2.2, xz.y);
  out.world = w;
  out.clip = u.proj * (u.view * vec4f(w, 1.0));
  return out;
}

fn waveH(p : vec2f) -> f32 {
  let t = u.time;
  // Warped radius: impact rings follow organic contours, not compass circles.
  let r = length(p * vec2f(0.85, 1.25)) + 0.55 * vnoise(p * 1.1);
  return sin(p.x * 2.3 + t * 1.9) * 0.020
       + sin(p.y * 2.9 - t * 1.6 + 1.7) * 0.016
       + sin(p.x * 5.7 + p.y * 4.1 + t * 3.3) * 0.007
       + sin(p.x * 11.0 - p.y * 9.0 + t * 5.1) * 0.0030
       // Rings radiating from the impact point: the pool reacting to the fall.
       + sin(r * 26.0 - t * 16.0) * 0.022 * exp(-r * 1.3)
       + sin(p.x * 1.3 + p.y * 0.7 - t * 2.4 + u.wind * 0.6) * 0.004 * u.wind;
}

@fragment
fn fs_main(@location(0) w : vec3f) -> @location(0) vec4f {
  let e = 0.045;
  let h = waveH(w.xz);
  let hx = waveH(w.xz + vec2f(e, 0.0)) - h;
  let hz = waveH(w.xz + vec2f(0.0, e)) - h;
  let nW = normalize(vec3f(-(hx / e) * 0.55, 1.0, -(hz / e) * 0.55));
  let L = normalize(vec3f(0.40, 0.75, 0.45));
  let V = normalize(u.camPos - w);
  let H = normalize(L + V);
  let nh = max(dot(nW, H), 0.0);
  let spec = (pow(nh, 110.0) * 1.6 + pow(nh, 22.0) * 0.22) * (u.lightPow / 1.2);
  let fres = pow(1.0 - max(dot(nW, V), 0.0), 4.0);
  let deep = vec3f(0.016, 0.130, 0.250);
  let sky = vec3f(0.45, 0.62, 0.85);
  var col = mix(deep, sky, 0.16 + fres * 0.7);
  col = col + spec * vec3f(1.0, 0.97, 0.92) * 1.4;
  // Aerated foam at the impact: noise-warped radius breaks the circle, and a
  // second drifting noise chops it into patches instead of clean rings.
  let fw = w.xz * vec2f(1.0, 1.28) + vec2f(0.35, -0.15);
  // Angle-varying reach: foam extends in tongues per direction, so its
  // boundary is never a circle even in the long-time average.
  let az = atan2(fw.y, fw.x);
  let azN = vnoise(vec2f(az * 2.3, 4.0) * 2.5 + vec2f(u.time * 0.05, 0.0));
  let fr = length(fw) * (1.4 - 0.6 * azN) + 0.7 * vnoise(fw * 1.4 - u.time * 0.22);
  let ring = 0.55 + 0.10 * sin(fr * 22.0 - u.time * 11.0);
  let patchN = vnoise(fw * 5.2 + u.time * 1.1);
  let foam = exp(-fr * fr * 1.25) * ring * (0.18 + 1.25 * patchN) * (0.35 + 1.10 * azN);
  col = mix(col, vec3f(0.68, 0.80, 0.90), clamp(foam, 0.0, 0.45));
  // Distance fog into the sky color; reaches full sky well before the quad
  // edge so the water plane has no visible horizon boundary.
  let d = length(u.camPos - w);
  col = mix(col, sky, clamp((d - 8.0) / 26.0, 0.0, 1.0));
  return vec4f(col, 0.94);
}
"""

// ---------------------------------------------------------------------------
// WGSL: waterfall body — crossed sheets with scrolling streak noise and
// noise-eroded silhouette (the technique pros use instead of pure particles:
// two-sided sheet carries the body, particles are only spray/splash).
// ---------------------------------------------------------------------------

let sheetWGSL = renderUniformsWGSL + """
@group(0) @binding(0) var<uniform> u : U;

const HW : f32 = 0.58;
const Y0 : f32 = -2.25;
const Y1 : f32 = 2.85;

struct VSOut {
  @builtin(position) clip : vec4f,
  @location(0) world : vec3f,
  @location(1) nrm : vec3f,
};

@vertex
fn vs_main(@location(0) pos : vec3f, @location(1) nrm : vec3f) -> VSOut {
  var o : VSOut;
  let sway = u.wind * (0.045 * sin(u.time * 1.4 + pos.y * 1.6)
                     + 0.018 * sin(u.time * 2.9 + pos.y * 3.3));
  let wpos = pos + vec3f(sway, 0.0, sway * 0.35);
  o.world = wpos;
  o.nrm = nrm;
  o.clip = u.proj * (u.view * vec4f(wpos, 1.0));
  return o;
}

fn h21(p : vec2f) -> f32 {
  let q = fract(p * vec2f(127.1, 311.7));
  return fract((q.x + q.y) * q.x * q.y * 43758.5453);
}
fn vnoise(p : vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let w = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(h21(i + vec2f(0.0, 0.0)), h21(i + vec2f(1.0, 0.0)), w.x),
    mix(h21(i + vec2f(0.0, 1.0)), h21(i + vec2f(1.0, 1.0)), w.x),
    w.y);
}
// Vertical streaks scrolling downward; the two layers use non-harmonic
// scales and speeds so their repeat cycles never line up.
fn streaks(h : f32, v : f32) -> f32 {
  let a = vnoise(vec2f(h * 14.0, v * 2.1));
  let b = vnoise(vec2f(h * 31.0 - 7.0, v * 3.7 - 5.0));
  return a * 0.65 + b * 0.35;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  let w = in.world;
  let N = in.nrm;
  let V = normalize(u.camPos - w);
  var horiz = vec3f(1.0, 0.0, 0.0);
  if (abs(N.x) > 0.5) { horiz = vec3f(0.0, 0.0, 1.0); }
  let h = dot(w, horiz);
  let depth = clamp((w.y - Y0) / (Y1 - Y0), 0.0, 1.0);
  // Deeper water scrolls faster: the fall accelerates.
  let vflow = w.y * 1.15 + u.time * (2.4 + (1.0 - depth) * 3.2)
            + u.wind * 0.35 * sin(u.time * 1.1 + w.y * 1.7);
  // UV warp so streaks meander instead of sliding like striped wallpaper.
  let hW = h + 0.45 * vnoise(vec2f(h * 3.0, vflow * 0.7)) - 0.22
         + 0.09 * u.wind * sin(u.time * 1.3 + w.y * 1.9);
  let s = streaks(hW, vflow);
  // Large slow mask: aerated patches vs clearer glassy water.
  let aerMask = 0.55 + 0.75 * vnoise(vec2f(h * 1.7 + 3.0, w.y * 0.9 - u.time * 0.55));
  let aer = clamp(s * 0.65 * aerMask + 0.12 * aerMask
                + smoothstep(0.80, 1.0, depth) * 0.5
                + smoothstep(0.22, 0.0, depth) * 0.55, 0.0, 1.0);
  // Silhouette erosion: noise eats the edges so the sheet reads as liquid.
  let erode = streaks(hW * 2.7 + 13.0, vflow * 0.8 - 5.0);
  let silhouette = 1.0 - smoothstep(0.60, 1.05, abs(h) / HW - erode * 0.33);
  if (silhouette < 0.02) { discard; }
  let e = 0.05;
  let gx = (streaks(hW + e, vflow) - streaks(hW - e, vflow)) / (2.0 * e);
  let nW = normalize(N - horiz * gx * 0.25
                    + vec3f(0.0, 0.12 * sin(h * 19.0 + u.time * 4.0), 0.0));
  let L = normalize(u.lightView);
  let H = normalize(L + V);
  let spec = pow(max(dot(nW, H), 0.0), 90.0) * u.lightPow;
  let fres = pow(1.0 - abs(dot(nW, V)), 3.0);
  let deep = vec3f(0.028, 0.135, 0.255);
  let aer3 = vec3f(0.40, 0.53, 0.66);
  let sky = vec3f(0.45, 0.62, 0.85);
  var col = mix(deep, aer3, aer);
  col = mix(col, sky, fres * 0.30);
  col = col + vec3f(1.0, 0.98, 0.94) * spec * 0.7;
  let alpha = clamp((0.14 + aer * 0.50 + fres * 0.15) * silhouette, 0.0, 0.88);
  return vec4f(col, alpha);
}
"""

// ---------------------------------------------------------------------------
// WGSL: lingering mist at the impact zone (additive camera-facing quads)
// ---------------------------------------------------------------------------

let mistWGSL = renderUniformsWGSL + """
@group(0) @binding(0) var<uniform> u : U;

struct VSOut {
  @builtin(position) clip : vec4f,
  @location(0) local : vec2f,
  @location(1) seed : f32,
};

@vertex
fn vs_main(@location(0) corner : vec2f, @location(1) center : vec3f,
           @location(2) seed : f32) -> VSOut {
  var o : VSOut;
  let windDrift = u.wind * 0.16 * sin(u.time * 0.45 + seed * 5.0);
  let c = center + vec3f(sin(u.time * 0.23 + seed * 17.0) * 0.28 + windDrift,
                         sin(u.time * 0.17 + seed * 9.0) * 0.14,
                         cos(u.time * 0.19 + seed * 23.0) * 0.28 + windDrift * 0.35);
  let size = 0.55 + fract(seed * 7.13) * 0.55;
  let toCam = normalize(u.camPos - c);
  var right = cross(vec3f(0.0, 1.0, 0.0), toCam);
  if (dot(right, right) < 1e-6) { right = vec3f(1.0, 0.0, 0.0); }
  right = normalize(right);
  let upv = cross(toCam, right);
  let pos = c + right * (corner.x * size) + upv * (corner.y * size * 0.6);
  let vp = u.view * vec4f(pos, 1.0);
  o.clip = u.proj * vp;
  o.local = corner * 2.0;
  o.seed = seed;
  return o;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  let r2 = dot(in.local, in.local);
  let base = max(0.0, 1.0 - r2);
  let a = base * base * (0.14 + 0.05 * sin(u.time * 0.7 + in.seed * 31.0));
  let lightGain = 0.25 + 0.75 * u.lightPow;
  let col = vec3f(0.62, 0.72, 0.82) * lightGain;
  return vec4f(col * a, a);
}
"""

// ---------------------------------------------------------------------------
// Math helpers (float arrays, column-major)
// ---------------------------------------------------------------------------

let dot3 (a: float[]) (b: float[]) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

let cross3 (a: float[]) (b: float[]) =
    [| a[1] * b[2] - a[2] * b[1]
       a[2] * b[0] - a[0] * b[2]
       a[0] * b[1] - a[1] * b[0] |]

let norm3 (a: float[]) =
    let l = sqrt (dot3 a a)
    [| a[0] / l; a[1] / l; a[2] / l |]

let perspective (fovDeg: float) (aspect: float) (nearZ: float) (farZ: float) =
    let f = 1.0 / tan (fovDeg * 0.5 * Math.PI / 180.0)
    [| f / aspect; 0.; 0.; 0.
       0.; f; 0.; 0.
       0.; 0.; (farZ + nearZ) / (nearZ - farZ); -1.
       0.; 0.; 2.0 * farZ * nearZ / (nearZ - farZ); 0. |]

let lookAt (eye: float[]) (target: float[]) (up: float[]) =
    let z = norm3 [| eye[0] - target[0]; eye[1] - target[1]; eye[2] - target[2] |]
    let x = norm3 (cross3 up z)
    let y = cross3 z x
    [| x[0]; y[0]; z[0]; 0.
       x[1]; y[1]; z[1]; 0.
       x[2]; y[2]; z[2]; 0.
       -(dot3 x eye); -(dot3 y eye); -(dot3 z eye); 1. |]

// Rotate a world-space direction into view space using the view matrix basis
// rows packed in column-major order.
let dirToView (view: float[]) (d: float[]) =
    [| view[0] * d[0] + view[4] * d[1] + view[8] * d[2]
       view[1] * d[0] + view[5] * d[1] + view[9] * d[2]
       view[2] * d[0] + view[6] * d[1] + view[10] * d[2] |]

// ---------------------------------------------------------------------------
// GL-side helpers
// ---------------------------------------------------------------------------

let awaitAny (p: 'p) : Task<'T> = unbox p

let makeBuffer (device: GPUDevice) (label: string) (size: float) (usage: GPUBufferUsageFlags) =
    let d = createEmpty<GPUBufferDescriptor>
    d.label <- Some label
    d.size <- size
    d.usage <- usage
    device.createBuffer d

let bindBuffer (binding: float) (buffer: GPUBuffer) =
    let e = createEmpty<GPUBindGroupEntry>
    e.binding <- binding
    e.resource <- U6.Case4 buffer
    e

let module' = "water-demo" // avoid the reserved word in bindings

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

let init () = task {
    let canvas: HTMLCanvasElement = unbox (document.getElementById "gpu")
    let ctx: GPUCanvasContext = canvas.getContextWebGPU

    let! (adapterOpt: GPUAdapter option) = awaitAny (gpu.requestAdapter())
    match adapterOpt with
    | None ->
        printfn "WebGPU: no adapter available"
        return ()
    | Some adapter ->
        let! (device: GPUDevice) = awaitAny (adapter.requestDevice())
        device.onuncapturederror <-
            Some(fun (ev: GPUUncapturedErrorEvent) ->
                printfn "WebGPU error: %s" ev.error.message
                box ())

        let format = gpu.getPreferredCanvasFormat()

        let cfg = createEmpty<GPUCanvasConfiguration>
        cfg.device <- device
        cfg.format <- format
        cfg.alphaMode <- Some GPUCanvasAlphaMode.Opaque
        ctx.configure cfg

        let resize () =
            let dpr = window.devicePixelRatio
            canvas.width <- int (float canvas.clientWidth * dpr)
            canvas.height <- int (float canvas.clientHeight * dpr)

        resize ()
        window.addEventListener("resize", fun (_: Event) -> resize ()) |> ignore

        // -- depth texture (recreated on resize) -----------------------------
        let mutable depthView: GPUTextureView option = None
        let makeDepth () =
            let d = createEmpty<GPUTextureDescriptor>
            d.size <- U2.Case1 [| float canvas.width; float canvas.height; 1. |]
            d.format <- GPUTextureFormat.Depth24plus
            d.usage <- GPUTextureUsage.RenderAttachment
            let tex = device.createTexture d
            tex.createView()
        depthView <- Some (makeDepth ())
        window.addEventListener("resize", fun (_: Event) -> depthView <- Some (makeDepth ())) |> ignore

        // -- shader modules ---------------------------------------------------
        let mkModule (code: string) =
            let d = createEmpty<GPUShaderModuleDescriptor>
            d.label <- Some module'
            d.code <- code
            device.createShaderModule d

        let computeModule = mkModule computeWGSL
        let particleModule = mkModule particleWGSL
        let poolModule = mkModule poolWGSL
        let sheetModule = mkModule sheetWGSL
        let mistModule = mkModule mistWGSL

        // -- particle buffers (ping-pong) -------------------------------------
        let byteSize = float (maxParticleCount * strideFloats * 4)
        let mkParticles () =
            let arr =
                Microsoft.FSharp.Collections.Array.init (maxParticleCount * strideFloats) (fun _ -> 0.f)
            let fract x = x - floor x
            for i in 0 .. maxParticleCount - 1 do
                let o = i * strideFloats
                let rnd k =
                    let x = sin (float (i + 1) * 0.103 + k * 47.3) * 43758.5453
                    fract x
                let seed = rnd 9.
                let sp = fract (seed * 17.13 + 0.37)
                let r1 = rnd 1.
                let r2 = rnd 2.
                let r3 = rnd 3.
                let r4 = rnd 4.
                // Seed the scene already alive: mist in the cloud, foam on the
                // surface, droplets and core streaks spread along the fall.
                let (px, py, pz, vx, vy, vz, life) =
                    if sp >= 0.85 then
                        ((r1 * 2.0 - 1.0) * 1.35, poolY + r2 * 0.35, (r2 * 2.0 - 1.0) * 1.15,
                         (r1 - 0.5) * 0.9, 0.4 + r3 * 1.1, (r3 - 0.5) * 0.9, 1.0 + r4 * 1.4)
                    elif r1 < 0.14 then
                        let a = r2 * 6.2831
                        let rr = 0.25 + r3 * 1.6
                        (rr * cos a, poolY + 0.02, rr * sin a, 0., 0., 0., -(0.6 + r4 * 1.0))
                    elif sp >= 0.55 then
                        ((r1 * 2.0 - 1.0) * emitHalfW * 1.15,
                         poolY + 0.1 + r2 * (emitTop - poolY),
                         (r3 * 2.0 - 1.0) * emitHalfZ * 2.0,
                         (r1 - 0.5) * 2.2, -1.0 - r3 * 1.8, (r3 - 0.5) * 2.2, 1.4 + r4 * 1.8)
                    else
                        ((r1 * 2.0 - 1.0) * emitHalfW * 0.85,
                         poolY + 0.1 + r2 * (emitTop - poolY),
                         (r2 * 2.0 - 1.0) * emitHalfZ,
                         (r1 - 0.5) * 0.35, -2.4 - r3 * 1.8, (r2 - 0.5) * 0.30, 1.2 + r4 * 1.4)
                arr[o] <- float32 px
                arr[o + 1] <- float32 py
                arr[o + 2] <- float32 pz
                arr[o + 3] <- float32 vx
                arr[o + 4] <- float32 vy
                arr[o + 5] <- float32 vz
                arr[o + 6] <- float32 seed
                arr[o + 7] <- float32 life
            arr

        let storageUsage = GPUBufferUsage.CopyDst ||| GPUBufferUsage.Storage
        let pbuf =
            [| makeBuffer device "particles-a" byteSize storageUsage
               makeBuffer device "particles-b" byteSize storageUsage |]
        device.queue.writeBuffer(pbuf[0], 0., !! (mkParticles ()))

        // -- uniforms ----------------------------------------------------------
        let simData = Microsoft.FSharp.Collections.Array.init 16 (fun _ -> 0.f)
        let renderData = Microsoft.FSharp.Collections.Array.init 44 (fun _ -> 0.f)
        let simBuf = makeBuffer device "sim" 64. (GPUBufferUsage.CopyDst ||| GPUBufferUsage.Uniform)
        let renderBuf = makeBuffer device "render" 176. (GPUBufferUsage.CopyDst ||| GPUBufferUsage.Uniform)

        // -- geometry -----------------------------------------------------------
        let quadData: float32[] = [| 0.f; 0.f; 1.f; 0.f; 0.f; 1.f; 1.f; 1.f |]
        let quadBuf = makeBuffer device "quad" 32. (GPUBufferUsage.CopyDst ||| GPUBufferUsage.Vertex)
        device.queue.writeBuffer(quadBuf, 0., !!quadData)

        let poolData: float32[] =
            [| -60.f; 60.f; 60.f; 60.f; -60.f; -60.f; 60.f; -60.f |]
        let poolBuf = makeBuffer device "pool" 32. (GPUBufferUsage.CopyDst ||| GPUBufferUsage.Vertex)
        device.queue.writeBuffer(poolBuf, 0., !!poolData)

        // -- waterfall sheets (crossed grid, triangle list) ----------------------
        // Layout per vertex: pos(3)@0 normal(3)@12, stride 24.
        let sheetHW = 0.58
        let sheetY1 = emitTop + 0.15
        let sheetY0 = poolY - 0.05
        let sheetVerts = ResizeArray<float32>()
        let addV (vals: float list) = for v in vals do sheetVerts.Add(float32 v)
        let sheetCols, sheetRows = 12, 22
        for sheet in 0 .. 1 do
            for j in 0 .. sheetRows - 1 do
                for i in 0 .. sheetCols - 1 do
                    let u0 = float i / float sheetCols
                    let u1 = float (i + 1) / float sheetCols
                    let v0 = float j / float sheetRows
                    let v1 = float (j + 1) / float sheetRows
                    let quad = [ (u0, v0); (u1, v0); (u1, v1); (u0, v0); (u1, v1); (u0, v1) ]
                    for (uu, vv) in quad do
                        let hh = (uu * 2.0 - 1.0) * sheetHW
                        let y = sheetY0 + vv * (sheetY1 - sheetY0)
                        // Slight downstream bulge so crossed sheets read as a volume.
                        let bulge = 0.10 * sin (vv * 3.14159)
                        if sheet = 0 then addV [ hh; y; bulge; 0.; 0.; 1. ]
                        else addV [ bulge; y; hh; 1.; 0.; 0. ]
        let sheetData: float32[] =
            Microsoft.FSharp.Collections.Array.init sheetVerts.Count (fun i -> sheetVerts[i])
        let sheetVertCount = sheetData.Length / 6
        let sheetBuf =
            makeBuffer device "sheet" (float (sheetData.Length * 4))
                (GPUBufferUsage.CopyDst ||| GPUBufferUsage.Vertex)
        device.queue.writeBuffer(sheetBuf, 0., !!sheetData)

        // -- mist quads ------------------------------------------------------------
        // Layout per vertex: corner(2)@0 center(3)@8 seed(1)@20, stride 24.
        let mistCenters =
            [ (0.0, poolY + 0.55, 0.0); (0.75, poolY + 0.30, 0.15); (-0.7, poolY + 0.25, -0.2)
              (0.15, poolY + 0.20, 0.8); (-0.2, poolY + 0.35, -0.75); (0.0, poolY + 1.20, 0.0) ]
        let mistVerts = ResizeArray<float32>()
        mistCenters
        |> List.iteri (fun k (cx, cy, cz) ->
            let seed = float (k + 1) * 0.137
            let quad = [ (-1., -1.); (1., -1.); (1., 1.); (-1., -1.); (1., 1.); (-1., 1.) ]
            for (lx, ly) in quad do
                for v in [ lx; ly; cx; cy; cz; seed ] do mistVerts.Add(float32 v))
        let mistData: float32[] =
            Microsoft.FSharp.Collections.Array.init mistVerts.Count (fun i -> mistVerts[i])
        let mistVertCount = mistData.Length / 6
        let mistBuf =
            makeBuffer device "mist" (float (mistData.Length * 4))
                (GPUBufferUsage.CopyDst ||| GPUBufferUsage.Vertex)
        device.queue.writeBuffer(mistBuf, 0., !!mistData)

        // -- pipelines -----------------------------------------------------------
        let blendState (additive: bool) =
            let bs = createEmpty<GPUBlendState>
            let c = createEmpty<GPUBlendComponent>
            if additive then
                c.srcFactor <- Some GPUBlendFactor.One
                c.dstFactor <- Some GPUBlendFactor.One
            else
                c.srcFactor <- Some GPUBlendFactor.SrcAlpha
                c.dstFactor <- Some GPUBlendFactor.OneMinusSrcAlpha
            let a = createEmpty<GPUBlendComponent>
            a.srcFactor <- Some GPUBlendFactor.One
            a.dstFactor <- Some GPUBlendFactor.OneMinusSrcAlpha
            bs.color <- c
            bs.alpha <- a
            bs

        let vertexState (mod': GPUShaderModule) (entry: string) (stride: float) (loc: float) (fmt: GPUVertexFormat) =
            let vs = createEmpty<GPUVertexState>
            vs.``module`` <- mod'
            vs.entryPoint <- Some entry
            let attr = createEmpty<GPUVertexAttribute>
            attr.format <- fmt
            attr.offset <- 0.
            attr.shaderLocation <- loc
            let buf = createEmpty<GPUVertexBufferLayout>
            buf.arrayStride <- stride
            buf.stepMode <- Some GPUVertexStepMode.Vertex
            buf.attributes <- ResizeArray [ attr ]
            vs.buffers <- Some (ResizeArray [ buf ])
            vs

        let vertexStateAttrs (mod': GPUShaderModule) (entry: string) (stride: float)
                             (attrsSpec: (float * GPUVertexFormat) list) =
            let vs = createEmpty<GPUVertexState>
            vs.``module`` <- mod'
            vs.entryPoint <- Some entry
            let attrs =
                ResizeArray [ for (i, (off, fmt)) in List.indexed attrsSpec do
                                  let a = createEmpty<GPUVertexAttribute>
                                  a.format <- fmt
                                  a.offset <- off
                                  a.shaderLocation <- float i
                                  a ]
            let buf = createEmpty<GPUVertexBufferLayout>
            buf.arrayStride <- stride
            buf.stepMode <- Some GPUVertexStepMode.Vertex
            buf.attributes <- attrs
            vs.buffers <- Some (ResizeArray [ buf ])
            vs

        let colorTarget (additive: bool) =
            let t = createEmpty<GPUColorTargetState>
            t.format <- format
            t.blend <- Some (blendState additive)
            ResizeArray [ t ]

        let depthState (write: bool) =
            let d = createEmpty<GPUDepthStencilState>
            d.format <- GPUTextureFormat.Depth24plus
            d.depthWriteEnabled <- Some write
            d.depthCompare <- Some GPUCompareFunction.Less
            d

        // particle pipeline (instanced billboards, depth test but no write)
        let pd = createEmpty<GPURenderPipelineDescriptor>
        pd.label <- Some "particles"
        pd.layout <- U2.Case2 GPUAutoLayoutMode.Auto
        pd.vertex <- vertexState particleModule "vs_main" 8. 0. GPUVertexFormat.Float32x2
        let fs = createEmpty<GPUFragmentState>
        fs.``module`` <- particleModule
        fs.entryPoint <- Some "fs_main"
        fs.targets <- colorTarget true
        pd.fragment <- Some fs
        let prim = createEmpty<GPUPrimitiveState>
        prim.topology <- Some GPUPrimitiveTopology.TriangleStrip
        pd.primitive <- Some prim
        pd.depthStencil <- Some (depthState false)
        let particlePipeline = device.createRenderPipeline pd

        // sheet pipeline (two-sided flow curtain, depth test but no write)
        let sd = createEmpty<GPURenderPipelineDescriptor>
        sd.label <- Some "sheet"
        sd.layout <- U2.Case2 GPUAutoLayoutMode.Auto
        sd.vertex <-
            vertexStateAttrs sheetModule "vs_main" 24.
                [ (0., GPUVertexFormat.Float32x3); (12., GPUVertexFormat.Float32x3) ]
        let fs3 = createEmpty<GPUFragmentState>
        fs3.``module`` <- sheetModule
        fs3.entryPoint <- Some "fs_main"
        fs3.targets <- colorTarget false
        sd.fragment <- Some fs3
        let prim3 = createEmpty<GPUPrimitiveState>
        prim3.topology <- Some GPUPrimitiveTopology.TriangleList
        prim3.cullMode <- Some GPUCullMode.None
        sd.primitive <- Some prim3
        sd.depthStencil <- Some (depthState false)
        let sheetPipeline = device.createRenderPipeline sd

        // mist pipeline (additive camera-facing quads)
        let md = createEmpty<GPURenderPipelineDescriptor>
        md.label <- Some "mist"
        md.layout <- U2.Case2 GPUAutoLayoutMode.Auto
        md.vertex <-
            vertexStateAttrs mistModule "vs_main" 24.
                [ (0., GPUVertexFormat.Float32x2); (8., GPUVertexFormat.Float32x3)
                  (20., GPUVertexFormat.Float32) ]
        let fs4 = createEmpty<GPUFragmentState>
        fs4.``module`` <- mistModule
        fs4.entryPoint <- Some "fs_main"
        fs4.targets <- colorTarget true
        md.fragment <- Some fs4
        let prim4 = createEmpty<GPUPrimitiveState>
        prim4.topology <- Some GPUPrimitiveTopology.TriangleList
        md.primitive <- Some prim4
        md.depthStencil <- Some (depthState false)
        let mistPipeline = device.createRenderPipeline md

        // pool pipeline (writes depth)
        let pl = createEmpty<GPURenderPipelineDescriptor>
        pl.label <- Some "pool"
        pl.layout <- U2.Case2 GPUAutoLayoutMode.Auto
        pl.vertex <- vertexState poolModule "vs_main" 8. 0. GPUVertexFormat.Float32x2
        let fs2 = createEmpty<GPUFragmentState>
        fs2.``module`` <- poolModule
        fs2.entryPoint <- Some "fs_main"
        fs2.targets <- colorTarget false
        pl.fragment <- Some fs2
        let prim2 = createEmpty<GPUPrimitiveState>
        prim2.topology <- Some GPUPrimitiveTopology.TriangleStrip
        pl.primitive <- Some prim2
        pl.depthStencil <- Some (depthState true)
        let poolPipeline = device.createRenderPipeline pl

        // compute pipeline
        let cd = createEmpty<GPUComputePipelineDescriptor>
        cd.label <- Some "physics"
        cd.layout <- U2.Case2 GPUAutoLayoutMode.Auto
        let cs = createEmpty<GPUProgrammableStage>
        cs.``module`` <- computeModule
        cs.entryPoint <- Some "simStep"
        cd.compute <- cs
        let computePipeline = device.createComputePipeline cd

        // -- bind groups -----------------------------------------------------------
        // render bind group per ping-pong orientation (uniform @0, particles @1)
        let mkRenderBG (particles: GPUBuffer) =
            let d = createEmpty<GPUBindGroupDescriptor>
            d.layout <- particlePipeline.getBindGroupLayout 0.
            d.entries <- ResizeArray [ bindBuffer 0. renderBuf; bindBuffer 1. particles ]
            device.createBindGroup d
        let renderBG = [| mkRenderBG pbuf[0]; mkRenderBG pbuf[1] |]

        let mkPoolBG () =
            let d = createEmpty<GPUBindGroupDescriptor>
            d.layout <- poolPipeline.getBindGroupLayout 0.
            d.entries <- ResizeArray [ bindBuffer 0. renderBuf ]
            device.createBindGroup d
        let poolBG = mkPoolBG ()

        let mkUniformBG (layout: GPUBindGroupLayout) (name: string) =
            let d = createEmpty<GPUBindGroupDescriptor>
            d.layout <- layout
            d.entries <- ResizeArray [ bindBuffer 0. renderBuf ]
            device.createBindGroup d
        let sheetBG = mkUniformBG (sheetPipeline.getBindGroupLayout 0.) "sheetBG"
        let mistBG = mkUniformBG (mistPipeline.getBindGroupLayout 0.) "mistBG"

        let mkSimBG (srcB: GPUBuffer) (dstB: GPUBuffer) =
            let d = createEmpty<GPUBindGroupDescriptor>
            d.layout <- computePipeline.getBindGroupLayout 0.
            d.entries <- ResizeArray [ bindBuffer 0. srcB; bindBuffer 1. dstB; bindBuffer 2. simBuf ]
            device.createBindGroup d
        let simBG = [| mkSimBG pbuf[0] pbuf[1]; mkSimBG pbuf[1] pbuf[0] |]

        // -- control panel -------------------------------------------------------
        // lil-gui writes straight into this plain object; the frame loop reads
        // it back every frame, so edits take effect live.
        let guiParams = createObj []
        guiParams?paused <- false
        guiParams?particles <- float defaultParticleCount
        guiParams?speed <- 1.0
        guiParams?wind <- 2.6
        guiParams?light <- 1.2
        guiParams?radius <- 7.6
        guiParams?height <- 0.15
        guiParams?pitch <- 7.0
        guiParams?fov <- 48.0
        guiParams?orbit <- 1.0
        window?__params <- guiParams
        let camCtrls = buildPanel guiParams
        let syncPanel () = for c in camCtrls do updateDisplay c

        // -- interactive camera --------------------------------------------------
        // three.js OrbitControls conventions: left drag orbits, right (or shift)
        // drag pans, wheel dollies, arrows orbit, +/- zoom, space pauses.
        let mutable camYaw = 0.15
        let mutable panX = 0.0
        let mutable panZ = 0.0
        let mutable dragging = 0
        let mutable lastX = 0.0
        let mutable lastY = 0.0
        let mutable lastInteract = 0.0
        let nowS () = wallNow ()
        let bumpPitch (d: float) =
            let p : float = guiParams?pitch
            guiParams?pitch <- max -5.0 (min 75.0 (p + d))
        let bumpZoom (f: float) =
            let d : float = guiParams?radius
            guiParams?radius <- max 3.0 (min 24.0 (d * f))

        canvas.addEventListener("pointerdown", fun (e: Event) ->
            let pe = e :?> PointerEvent
            dragging <- (if pe.button = 2 || pe.shiftKey then 2 else 1)
            lastX <- pe.clientX
            lastY <- pe.clientY
            lastInteract <- nowS ()
            setCursor canvas (if dragging = 2 then "move" else "grabbing")) |> ignore

        window.addEventListener("pointermove", fun (e: Event) ->
            let pe = e :?> PointerEvent
            if dragging <> 0 then
                let dx = pe.clientX - lastX
                let dy = pe.clientY - lastY
                lastX <- pe.clientX
                lastY <- pe.clientY
                lastInteract <- nowS ()
                if dragging = 1 then
                    camYaw <- camYaw - dx * 0.006
                    bumpPitch (-dy * 0.25)
                else
                    let d : float = guiParams?radius
                    let s = d * 0.0016
                    panX <- panX - dx * s * cos camYaw
                    panZ <- panZ + dx * s * sin camYaw
                    let hy : float = guiParams?height
                    guiParams?height <- hy + dy * s
                syncPanel ()) |> ignore

        window.addEventListener("pointerup", fun (_: Event) ->
            dragging <- 0
            setCursor canvas "grab") |> ignore

        window.addEventListener("pointercancel", fun (_: Event) ->
            dragging <- 0
            setCursor canvas "grab") |> ignore

        canvas.addEventListener("wheel", fun (e: Event) ->
            let we = e :?> WheelEvent
            bumpZoom (exp (we.deltaY * 0.0012))
            lastInteract <- nowS ()
            syncPanel ()) |> ignore

        canvas.addEventListener("contextmenu", fun (e: Event) -> e.preventDefault()) |> ignore

        window.addEventListener("keydown", fun (e: Event) ->
            let ke = e :?> KeyboardEvent
            let t = ke.target :?> HTMLElement
            let onInput = not (isNull t) && t.tagName = "INPUT"
            if not onInput then
                let step = if ke.shiftKey then 4.0 else 1.0
                let mutable handled = true
                match ke.key with
                | "ArrowLeft" -> camYaw <- camYaw + 0.06 * step
                | "ArrowRight" -> camYaw <- camYaw - 0.06 * step
                | "ArrowUp" -> bumpPitch (2.5 * step)
                | "ArrowDown" -> bumpPitch (-2.5 * step)
                | "+" | "=" -> bumpZoom 0.92
                | "-" | "_" -> bumpZoom 1.08
                | " " ->
                    let p : bool = guiParams?paused
                    guiParams?paused <- not p
                | _ -> handled <- false
                if handled then
                    ke.preventDefault ()
                    lastInteract <- nowS ()
                    syncPanel ()) |> ignore

        // -- frame loop -----------------------------------------------------------
        let lightWorld = norm3 [| 0.40; 0.75; 0.45 |]
        let put (arr: float32[]) (i: int) (src: float[]) =
            for k in 0 .. src.Length - 1 do arr[i + k] <- float32 src[k]
        let mutable last = 0.
        let mutable flip = 0
        let mutable frames = 0
        let mutable simTime = 0.0
        let hudEl = document.getElementById "hud"
        let mutable hudParticles = -1

        let mutable frame : float -> unit = fun _ -> ()
        frame <- fun (tms: float) ->
            let wall = tms * 0.001
            let rawDt =
                if last = 0. then 0.016
                else max 0.0001 (min 0.033 (wall - last))
            last <- wall
            // Paused or slowed: dt is the only clock. Shaders see a frozen
            // u.time, so waves and orbit stop with the water.
            let paused : bool = guiParams?paused
            let speed : float = guiParams?speed
            let dt = if paused then 0.0 else rawDt * speed
            simTime <- simTime + dt
            let now = simTime
            let wind : float = guiParams?wind
            let light : float = guiParams?light
            let particles =
                max 64 (min maxParticleCount ((int (float guiParams?particles)) / 64 * 64))

            if particles <> hudParticles then
                hudParticles <- particles
                hudEl.textContent <-
                    sprintf "%dk GPU-physics water · drag: orbit · right-drag: pan · wheel: zoom · space: pause"
                        (particles / 1000)

            // physics uniforms
            simData[0] <- float32 now
            simData[1] <- float32 dt
            simData[2] <- float32 particles
            simData[3] <- float32 poolY
            put simData 4 [| 0.; -19.; 0. |]
            simData[7] <- float32 wind
            simData[8] <- float32 emitTop
            simData[9] <- float32 emitHalfW
            simData[10] <- float32 emitHalfZ
            device.queue.writeBuffer(simBuf, 0., !!simData)

            // orbit camera: yaw/pitch/distance around a pannable target.
            // Auto-orbit resumes 2 s after the last interaction.
            let camDist : float = guiParams?radius
            let camFov : float = guiParams?fov
            let orbit : float = guiParams?orbit
            if orbit > 0.0 && wall - lastInteract > 2.0 then
                camYaw <- camYaw + dt * 0.11 * orbit
            let pitchDeg : float = guiParams?pitch
            let pitch = pitchDeg * 0.0174533
            let tgtY : float = guiParams?height
            let cp = cos pitch
            let eye =
                [| panX + camDist * cp * sin camYaw
                   tgtY + camDist * sin pitch
                   panZ + camDist * cp * cos camYaw |]
            let view = lookAt eye [| panX; tgtY; panZ |] [| 0.; 1.; 0. |]
            let proj = perspective camFov (float canvas.width / float canvas.height) 0.1 220.
            put renderData 0 view
            put renderData 16 proj
            put renderData 32 eye
            renderData[35] <- float32 now
            renderData[36] <- float32 wind
            put renderData 40 (dirToView view lightWorld)
            renderData[43] <- float32 light
            device.queue.writeBuffer(renderBuf, 0., !!renderData)

            let enc = device.createCommandEncoder()

            // physics step: ping-pong buffer pair flips each frame
            let next = flip ^^^ 1
            do
                let cp = enc.beginComputePass()
                cp.setPipeline computePipeline
                cp.setBindGroup(0., Some simBG[flip])
                cp.dispatchWorkgroups(float (particles / 64))
                cp.``end``()

            do
                let pass =
                    enc.beginRenderPass (
                        let d = createEmpty<GPURenderPassDescriptor>
                        let ca = createEmpty<GPURenderPassColorAttachment>
                        ca.view <- U2.Case2 (ctx.getCurrentTexture().createView())
                        ca.clearValue <- Some (U2.Case1 [| 0.45; 0.62; 0.85; 1.0 |])
                        ca.loadOp <- GPULoadOp.Clear
                        ca.storeOp <- GPUStoreOp.Store
                        d.colorAttachments <- ResizeArray [ ca ]
                        d.depthStencilAttachment <-
                            Some
                                (let da = createEmpty<GPURenderPassDepthStencilAttachment>
                                 da.view <- U2.Case2 depthView.Value
                                 da.depthLoadOp <- Some GPULoadOp.Clear
                                 da.depthStoreOp <- Some GPUStoreOp.Discard
                                 da.depthClearValue <- Some 1.
                                 da)
                        d
                    )
                // pool first (fills depth), then splashes on top
                pass.setPipeline poolPipeline
                pass.setVertexBuffer(0., Some poolBuf)
                pass.setBindGroup(0., Some poolBG)
                pass.draw 4.
                pass.setPipeline sheetPipeline
                pass.setVertexBuffer(0., Some sheetBuf)
                pass.setBindGroup(0., Some sheetBG)
                pass.draw (float sheetVertCount)
                pass.setPipeline particlePipeline
                pass.setVertexBuffer(0., Some quadBuf)
                pass.setBindGroup(0., Some renderBG[next])
                pass.draw(4., float particles)
                pass.setPipeline mistPipeline
                pass.setVertexBuffer(0., Some mistBuf)
                pass.setBindGroup(0., Some mistBG)
                pass.draw (float mistVertCount)
                pass.``end``()

            device.queue.submit (ResizeArray [ enc.finish() ])
            flip <- next
            frames <- frames + 1
            window?__frames <- float frames
            window.requestAnimationFrame (fun (t: float) -> frame t) |> ignore

        window.requestAnimationFrame (fun (t: float) -> frame t) |> ignore
}

init () |> ignore
