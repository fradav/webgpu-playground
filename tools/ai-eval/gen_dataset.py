#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Generate synthetic (request -> edited ReplShader.fs) pairs for the LoRA.

The shader body is a parameterized template that renders the canonical
repl/ReplShader.fs body with default slots. Every example randomizes the slots
and applies one edit template (change a constant, swap sin/cos, add a uniform,
...), so the model learns to apply the requested edit while copying the rest of
the file faithfully.

Writes train.jsonl / valid.jsonl in mlx_lm's ChatDataset format
({"messages": [system, user, assistant]}); the prompts are byte-identical to
the browser's (repl/ai-prompt.json).

Usage:
  uv run tools/ai-eval/gen_dataset.py --train 400 --valid 48 --out tools/ai-eval/dataset
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT_FILE = ROOT / "repl" / "ai-prompt.json"
BASE_SHADER = ROOT / "repl" / "ReplShader.fs"

TEMPLATE = """module ReplShader

open Wgsl
open Wgsl.Dsl

let shader () : CModule =
    let m = Shader("repl")

    // -- host contract: fullscreen-triangle vertex stage --------------------
    m.Entry("vs_main", fun () ->
        let id = m.Input("VertexId", CType.u32)
        let p =
            m.Declare("p",
                condE (eq id (u 0u))
                    (vec2E (f -1.0) (f -1.0))
                    (condE (eq id (u 1u))
                        (vec2E (f 3.0) (f -1.0))
                        (vec2E (f -1.0) (f 3.0))))
        m.WriteOut("Positions", CType.vec4, vec4E (x p) (y p) (f 0.0) (f 1.0))
        m.WriteOut("Ndc", CType.vec2, p))

    // -- host-provided uniforms (see the buffer layout above) ---------------
    let time = m.Uniform("time", CType.f32)
    let frame = m.Uniform("frame", CType.f32)
    let mouse = m.Uniform("mouse", CType.vec2)
    let resolution = m.Uniform("resolution", CType.vec2)

    // -- the part you actually rewrite --------------------------------------
    m.Entry("fs_main", fun () ->
        let ndc = m.Input("Ndc", CType.vec2)
        let aspect = m.Declare("aspect", x resolution / y resolution)
        let p = m.Declare("p", vec2E (x ndc * aspect) (y ndc))

        // warp the plane with a slow circular drift
        let q =
            m.Declare("q",
                p + vec2E (sin (y p * (f @warp_x_f@) + time)) (cos (x p * (f @warp_y_f@) - time * (f @warp_y_t@)))
                    * (f @warp_amp@))

        let d = m.Declare("d", length (p - mouse))
        let bands =
            m.Declare("bands",
                sin (x q * (f @b1_f@) + time)
                + sin (y q * (f @b2_f@) - time * (f @b2_t@))
                + sin ((x q + y q) * (f @b3_f@) + time * (f @b3_t@)))

        // iq cosine palette over the band field
        let t = m.Declare("t", bands * (f @t_b@) + time * (f @t_t@))
        let col =
            m.Declare("col",
                vec3E
                    (f 0.5 + f 0.5 * sin t)
                    (f 0.5 + f 0.5 * sin (t + f @pal1@))
                    (f 0.5 + f 0.5 * sin (t + f @pal2@)))

        let vig = m.Declare("vig", smoothstep (f @vig_hi@) (f @vig_lo@) (length p))
        let glow = m.Declare("glow", f @glow_s@ / (d * d + f @glow_r@))
        let finalCol =
            m.Declare("finalCol",
                col * vig * (f @vig_amt@) + vec3E (f @c_r@) (f @c_g@) (f @c_b@) * glow)

        m.WriteOut("out_color", CType.vec4,
            vec4E (x finalCol) (y finalCol) (z finalCol) (f @alpha@)))

    m.Build()

/// The host page imports this: the assembled WGSL text of the module above.
let build () : string =
    (Wgsl.Backend.Assemble.assemble Wgsl.Backend.Config.defaultConfig (shader ())).code

/// The host page imports this too: how to fill the uniform buffer. Returns
/// `{ size : int; fields : { name : string; offset : int; kind : int }[] }`
/// where kind 0 = f32, kind 1 = vec2<f32>, kind -1 = the host cannot fill it.
let host () : obj =
    let sh = Wgsl.Backend.Assemble.assemble Wgsl.Backend.Config.defaultConfig (shader ())
    match sh.iface.uniformBuffers with
    | [] ->
        {| size = 0; fields = Array.empty |} :> obj
    | b :: _ ->
        let fields =
            b.fields
            |> List.map (fun fld ->
                let kind =
                    if fld.ctype = CType.f32 then 0
                    elif fld.ctype = CType.vec2 then 1
                    else -1
                {| name = fld.name; offset = fld.offset; kind = kind |})
            |> Array.ofList
        {| size = b.size; fields = fields |} :> obj"""

DEFAULTS = {
    "warp_x_f": 10.0,
    "warp_y_f": 2.0,
    "warp_y_t": 0.7,
    "warp_amp": 0.35,
    "b1_f": 5.0,
    "b2_f": 4.0,
    "b2_t": 1.3,
    "b3_f": 3.0,
    "b3_t": 0.5,
    "t_b": 0.5,
    "t_t": 0.4,
    "pal1": 2.094,
    "pal2": 4.189,
    "vig_hi": 2.0,
    "vig_lo": 0.3,
    "glow_s": 0.06,
    "glow_r": 0.02,
    "vig_amt": 0.8,
    "c_r": 1.0,
    "c_g": 0.85,
    "c_b": 0.55,
    "alpha": 1.0,
}

# name: (lo, hi, step)
RANGES = {
    "warp_x_f": (1.0, 12.0, 0.5),
    "warp_y_f": (1.0, 8.0, 0.5),
    "warp_y_t": (0.2, 2.0, 0.1),
    "warp_amp": (0.05, 0.8, 0.05),
    "b1_f": (1.0, 9.0, 0.5),
    "b2_f": (1.0, 9.0, 0.5),
    "b2_t": (0.2, 2.5, 0.1),
    "b3_f": (1.0, 8.0, 0.5),
    "b3_t": (0.1, 2.0, 0.1),
    "t_b": (0.1, 1.5, 0.1),
    "t_t": (0.1, 1.5, 0.1),
    "pal1": (0.5, 3.5, 0.05),
    "pal2": (3.5, 6.5, 0.05),
    "vig_hi": (1.0, 3.0, 0.1),
    "vig_lo": (0.1, 0.8, 0.05),
    "glow_s": (0.02, 0.3, 0.01),
    "glow_r": (0.01, 0.2, 0.01),
    "vig_amt": (0.2, 1.2, 0.05),
    "c_r": (0.0, 1.0, 0.05),
    "c_g": (0.0, 1.0, 0.05),
    "c_b": (0.0, 1.0, 0.05),
    "alpha": (0.2, 1.0, 0.05),
}

# slot -> request template ({old} / {new} formatted literals)
SLOT_REQUESTS = {
    "warp_x_f": "In the `q` warp, change the first component's frequency `(f {old})` to `(f {new})`.",
    "warp_y_f": "In the `q` warp, change the second component's frequency `(f {old})` to `(f {new})`.",
    "warp_y_t": "In the `q` warp, change the second component's time multiplier `(f {old})` to `(f {new})`.",
    "warp_amp": "Change the warp amplitude `(f {old})` to `(f {new})`.",
    "b1_f": "In the `bands` declaration, change the first sine's q.x frequency from `(f {old})` to `(f {new})`.",
    "b2_f": "In the `bands` declaration, change the second sine's q.y frequency from `(f {old})` to `(f {new})`.",
    "b2_t": "In the `bands` declaration, change the second sine's time multiplier `(f {old})` to `(f {new})`.",
    "b3_f": "In the `bands` declaration, change the third sine's frequency `(f {old})` to `(f {new})`.",
    "b3_t": "In the `bands` declaration, change the third sine's time multiplier `(f {old})` to `(f {new})`.",
    "t_b": "In the `t` declaration, change the `bands` multiplier from `(f {old})` to `(f {new})`.",
    "t_t": "In the `t` declaration, change the time drift `time * (f {old})` to `time * (f {new})`.",
    "pal1": "In the `col` palette, change the first phase offset `f {old}` to `f {new}`.",
    "pal2": "In the `col` palette, change the second phase offset `f {old}` to `f {new}`.",
    "glow_s": "Change the glow strength from `{old}` to `{new}`.",
    "glow_r": "Change the glow radius constant `f {old}` to `f {new}`.",
    "vig_amt": "In `finalCol`, change the vignette amount `col * vig * (f {old})` to `col * vig * (f {new})`.",
    "alpha": "Set the output alpha to {new}: replace the final `(f {old})` of the `out_color` write with `(f {new})`.",
}

UNIFORM_NAMES = ["speed", "intensity", "phase", "scale", "offset", "gain", "bias", "hue", "saturation", "glowStrength"]

COLORS = {
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "orange": (1.0, 0.5, 0.0),
    "yellow": (1.0, 1.0, 0.0),
    "purple": (0.5, 0.0, 1.0),
    "cyan": (0.0, 1.0, 1.0),
    "white": (1.0, 1.0, 1.0),
    "black": (0.0, 0.0, 0.0),
    "pink": (1.0, 0.4, 0.7),
}


def fmt(x: float) -> str:
    s = f"{x:.3f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return s


def render(slots: dict) -> str:
    out = TEMPLATE
    for k, v in slots.items():
        out = out.replace(f"@{k}@", fmt(v))
    assert "@" not in out, "unfilled placeholder"
    return out


def rand_value(rng: random.Random, lo: float, hi: float, step: float) -> float:
    n = round((hi - lo) / step)
    return round(lo + rng.randint(0, n) * step, 3)


def random_slots(rng: random.Random) -> dict:
    slots = {}
    for k, (lo, hi, step) in RANGES.items():
        slots[k] = rand_value(rng, lo, hi, step)
    if slots["vig_hi"] <= slots["vig_lo"]:
        slots["vig_hi"], slots["vig_lo"] = slots["vig_lo"] + 1.0, slots["vig_lo"]
    return slots


def pick_new(rng: random.Random, k: str, old: float) -> float:
    lo, hi, step = RANGES[k]
    for _ in range(100):
        v = rand_value(rng, lo, hi, step)
        if abs(v - old) > 1e-9:
            return v
    return round(old + step, 3)


def slot_edit(rng: random.Random, slots: dict):
    k = rng.choice(list(SLOT_REQUESTS))
    new = pick_new(rng, k, slots[k])
    request = SLOT_REQUESTS[k].format(old=fmt(slots[k]), new=fmt(new))
    new_slots = dict(slots)
    new_slots[k] = new
    return request, render(new_slots)


def vig_edges(rng: random.Random, slots: dict):
    hi = pick_new(rng, "vig_hi", slots["vig_hi"])
    lo = pick_new(rng, "vig_lo", slots["vig_lo"])
    request = (
        f"Change the vignette `smoothstep (f {fmt(slots['vig_hi'])}) (f {fmt(slots['vig_lo'])}) (length p)` "
        f"to `smoothstep (f {fmt(hi)}) (f {fmt(lo)}) (length p)`."
    )
    s = dict(slots, vig_hi=hi, vig_lo=lo)
    return request, render(s)


def palette_offsets(rng: random.Random, slots: dict):
    p1 = pick_new(rng, "pal1", slots["pal1"])
    p2 = pick_new(rng, "pal2", slots["pal2"])
    request = (
        f"In the `col` palette, change the phase offsets `f {fmt(slots['pal1'])}` and `f {fmt(slots['pal2'])}` "
        f"to `f {fmt(p1)}` and `f {fmt(p2)}`."
    )
    return request, render(dict(slots, pal1=p1, pal2=p2))


def glow_color(rng: random.Random, slots: dict):
    r, g, b = (pick_new(rng, k, slots[k]) for k in ("c_r", "c_g", "c_b"))
    request = (
        f"Tint the glow color: replace `vec3E (f {fmt(slots['c_r'])}) (f {fmt(slots['c_g'])}) (f {fmt(slots['c_b'])})` "
        f"with `vec3E (f {fmt(r)}) (f {fmt(g)}) (f {fmt(b)})`."
    )
    return request, render(dict(slots, c_r=r, c_g=g, c_b=b))


def band_time_mul(rng: random.Random, slots: dict):
    k = rand_value(rng, 1.5, 4.0, 0.5)
    old = f"sin (x q * (f {fmt(slots['b1_f'])}) + time)"
    new = f"sin (x q * (f {fmt(slots['b1_f'])}) + time * (f {fmt(k)}))"
    request = (
        f"In the `bands` declaration, multiply the `time` term of the first sine by {fmt(k)}, "
        f"so `{old}` becomes `{new}`."
    )
    body = render(slots)
    assert old in body
    return request, body.replace(old, new, 1)


def band_neg(rng: random.Random, slots: dict):
    k = rand_value(rng, 1.5, 4.0, 0.5)
    old = f"sin (x q * (f {fmt(slots['b1_f'])}) + time)"
    new = f"sin (x q * (f {fmt(slots['b1_f'])}) - time * (f {fmt(k)}))"
    request = f"In the `bands` declaration, change the first sine's `+ time` to `- time * (f {fmt(k)})`."
    body = render(slots)
    assert old in body
    return request, body.replace(old, new, 1)


def warp_swap(rng: random.Random, slots: dict):
    a = f"sin (y p * (f {fmt(slots['warp_x_f'])}) + time)"
    b = f"cos (x p * (f {fmt(slots['warp_y_f'])}) - time * (f {fmt(slots['warp_y_t'])}))"
    request = "In the `q` warp, swap `sin` and `cos`: the first component becomes `cos (...)` and the second `sin (...)`."
    body = render(slots)
    assert a in body and b in body
    body = body.replace(a, "cos " + a[4:], 1).replace(b, "sin " + b[4:], 1)
    return request, body


def warp_add(rng: random.Random, slots: dict):
    k = rand_value(rng, 0.1, 1.0, 0.05)
    old = f"sin (y p * (f {fmt(slots['warp_x_f'])}) + time)"
    new = f"sin (y p * (f {fmt(slots['warp_x_f'])}) + time + time * (f {fmt(k)}))"
    request = f"Add `+ time * (f {fmt(k)})` inside the `sin` of the first component of the `q` warp."
    body = render(slots)
    assert old in body
    return request, body.replace(old, new, 1)


def uniform_add(rng: random.Random, slots: dict):
    name = rng.choice(UNIFORM_NAMES)
    anchor = '    let resolution = m.Uniform("resolution", CType.vec2)\n'
    request = f"Add a new f32 uniform named `{name}` next to the other uniforms."
    body = render(slots)
    assert anchor in body
    return request, body.replace(anchor, anchor + f'    let {name} = m.Uniform("{name}", CType.f32)\n', 1)


def no_vignette(rng: random.Random, slots: dict):
    old = f"col * vig * (f {fmt(slots['vig_amt'])})"
    new = f"col * (f {fmt(slots['vig_amt'])})"
    request = f"Remove the vignette from the final color: replace `{old}` with `{new}`."
    body = render(slots)
    assert old in body
    return request, body.replace(old, new, 1)


def col_old_block(slots: dict) -> str:
    return (
        "        let col =\n"
        '            m.Declare("col",\n'
        "                vec3E\n"
        "                    (f 0.5 + f 0.5 * sin t)\n"
        f"                    (f 0.5 + f 0.5 * sin (t + f {fmt(slots['pal1'])}))\n"
        f"                    (f 0.5 + f 0.5 * sin (t + f {fmt(slots['pal2'])})))"
    )


def replace_col(slots: dict, new_block: str) -> str:
    body = render(slots)
    old_block = col_old_block(slots)
    assert old_block in body
    return body.replace(old_block, new_block, 1)


def const_color(rng: random.Random, slots: dict):
    r, g, b = (rand_value(rng, 0.0, 1.0, 0.05) for _ in range(3))
    new_block = (
        "        let col =\n"
        f'            m.Declare("col", vec3E (f {fmt(r)}) (f {fmt(g)}) (f {fmt(b)}))'
    )
    request = f"Replace the whole `col` cosine palette with the constant color `vec3E (f {fmt(r)}) (f {fmt(g)}) (f {fmt(b)})`."
    return request, replace_col(slots, new_block)


def palette_gradient_h(rng: random.Random, slots: dict):
    request = rng.choice([
        "Replace the cosine palette by a gradient.",
        "replace the cosine palette by a gradient",
        "replace the cosine palette with a gradient",
        "Replace the cosine palette by a horizontal gradient.",
        "Replace the `col` cosine palette with a horizontal gradient.",
        "Use a horizontal gradient instead of the cosine palette.",
    ])
    new_block = (
        "        let col =\n"
        '            m.Declare("col",\n'
        "                vec3E\n"
        "                    (f 0.5 + f 0.5 * x ndc)\n"
        "                    (f 0.35 + f 0.15 * x ndc)\n"
        "                    (f 0.65 - f 0.35 * x ndc))"
    )
    return request, replace_col(slots, new_block)


def palette_gradient_v(rng: random.Random, slots: dict):
    request = rng.choice([
        "Replace the cosine palette by a vertical gradient.",
        "replace the cosine palette by a vertical gradient",
        "Replace the `col` cosine palette with a vertical gradient.",
        "Use a vertical gradient instead of the cosine palette.",
    ])
    new_block = (
        "        let col =\n"
        '            m.Declare("col",\n'
        "                vec3E\n"
        "                    (f 0.5 + f 0.5 * y ndc)\n"
        "                    (f 0.45 - f 0.25 * y ndc)\n"
        "                    (f 0.35 + f 0.35 * y ndc))"
    )
    return request, replace_col(slots, new_block)


def palette_gradient_radial(rng: random.Random, slots: dict):
    request = rng.choice([
        "Replace the cosine palette by a radial gradient.",
        "replace the cosine palette by a radial gradient",
        "Replace the `col` cosine palette with a radial gradient.",
        "Use a radial gradient instead of the cosine palette.",
    ])
    new_block = (
        "        let col =\n"
        '            m.Declare("col",\n'
        "                vec3E\n"
        "                    (f 1.0 - length p * (f 0.5))\n"
        "                    (f 0.6 - length p * (f 0.3))\n"
        "                    (f 0.3 + length p * (f 0.4)))"
    )
    return request, replace_col(slots, new_block)


def palette_gradient_colors(rng: random.Random, slots: dict):
    c1, c2 = rng.sample(list(COLORS), 2)
    (r1, g1, b1), (r2, g2, b2) = COLORS[c1], COLORS[c2]
    axis = rng.choice(["x ndc", "y ndc"])
    request = f"Replace the cosine palette with a gradient from {c1} to {c2}."
    new_block = (
        "        let col =\n"
        '            m.Declare("col",\n'
        f"                lerp (f 0.5 + f 0.5 * {axis})\n"
        f"                    (vec3E (f {fmt(r1)}) (f {fmt(g1)}) (f {fmt(b1)}))\n"
        f"                    (vec3E (f {fmt(r2)}) (f {fmt(g2)}) (f {fmt(b2)})))"
    )
    return request, replace_col(slots, new_block)


def palette_solid_color(rng: random.Random, slots: dict):
    name = rng.choice(list(COLORS))
    r, g, b = COLORS[name]
    request = f"Replace the cosine palette with the solid color {name}."
    new_block = (
        "        let col =\n"
        f'            m.Declare("col", vec3E (f {fmt(r)}) (f {fmt(g)}) (f {fmt(b)}))'
    )
    return request, replace_col(slots, new_block)


def natural_swirl_red(rng: random.Random, slots: dict):
    k = rng.choice([1.5, 2.0, 2.5, 3.0])
    request = rng.choice([
        "Make the bands swirl faster and tint them red.",
        "make the bands swirl faster and tint them red",
        "Speed up the bands and tint the palette red.",
        "Make the bands oscillate faster and give them a red tint.",
    ])
    s = dict(slots, b2_t=round(slots["b2_t"] * k, 3), b3_t=round(slots["b3_t"] * k, 3))
    new_block = (
        "        let col =\n"
        '            m.Declare("col",\n'
        "                vec3E\n"
        "                    (f 0.6 + f 0.4 * sin t)\n"
        f"                    (f 0.1 + f 0.1 * sin (t + f {fmt(slots['pal1'])}))\n"
        f"                    (f 0.1 + f 0.1 * sin (t + f {fmt(slots['pal2'])})))"
    )
    body = replace_col(s, new_block)
    old_first = f"sin (x q * (f {fmt(slots['b1_f'])}) + time)"
    new_first = f"sin (x q * (f {fmt(slots['b1_f'])}) + time * (f {fmt(k)}))"
    assert old_first in body
    return request, body.replace(old_first, new_first, 1)


def natural_slow_blue(rng: random.Random, slots: dict):
    k = rng.choice([2.0, 3.0, 4.0])
    request = rng.choice([
        "Slow the animation down and shift the palette toward blue.",
        "slow the animation down and shift the palette toward blue",
        "Slow the animation down and tint the palette blue.",
        "Make the animation slower and shift the color toward blue.",
    ])
    s = dict(
        slots,
        warp_y_t=round(slots["warp_y_t"] / k, 3),
        b2_t=round(slots["b2_t"] / k, 3),
        b3_t=round(slots["b3_t"] / k, 3),
        t_t=round(slots["t_t"] / k, 3),
    )
    new_block = (
        "        let col =\n"
        '            m.Declare("col",\n'
        "                vec3E\n"
        "                    (f 0.1 + f 0.1 * sin t)\n"
        f"                    (f 0.2 + f 0.2 * sin (t + f {fmt(slots['pal1'])}))\n"
        f"                    (f 0.5 + f 0.5 * sin (t + f {fmt(slots['pal2'])})))"
    )
    body = replace_col(s, new_block)
    old_first = f"sin (x q * (f {fmt(slots['b1_f'])}) + time)"
    new_first = f"sin (x q * (f {fmt(slots['b1_f'])}) + time * (f {fmt(round(1.0 / k, 3))}))"
    assert old_first in body
    return request, body.replace(old_first, new_first, 1)


def band_pair(rng: random.Random, slots: dict):
    which = rng.choice(["second", "third"])
    if which == "second":
        nf = pick_new(rng, "b2_f", slots["b2_f"])
        nt = pick_new(rng, "b2_t", slots["b2_t"])
        request = (
            f"In the `bands` declaration, change the second sine's frequency `(f {fmt(slots['b2_f'])})` to `(f {fmt(nf)})` "
            f"and its time multiplier `(f {fmt(slots['b2_t'])})` to `(f {fmt(nt)})`."
        )
        return request, render(dict(slots, b2_f=nf, b2_t=nt))
    nf = pick_new(rng, "b3_f", slots["b3_f"])
    nt = pick_new(rng, "b3_t", slots["b3_t"])
    request = (
        f"In the `bands` declaration, change the third sine's frequency `(f {fmt(slots['b3_f'])})` to `(f {fmt(nf)})` "
        f"and its time multiplier `(f {fmt(slots['b3_t'])})` to `(f {fmt(nt)})`."
    )
    return request, render(dict(slots, b3_f=nf, b3_t=nt))


def bands_faster(rng: random.Random, slots: dict):
    k = rng.choice([1.5, 2.0, 2.5, 3.0])
    old_first = f"sin (x q * (f {fmt(slots['b1_f'])}) + time)"
    new_first = f"sin (x q * (f {fmt(slots['b1_f'])}) + time * (f {fmt(k)}))"
    request = f"Make the bands oscillate {fmt(k)} times faster by scaling every time multiplier in the `bands` declaration by {fmt(k)}."
    s = dict(slots, b2_t=round(slots["b2_t"] * k, 3), b3_t=round(slots["b3_t"] * k, 3))
    body = render(s).replace(old_first, new_first, 1)
    return request, body


def bands_slower(rng: random.Random, slots: dict):
    k = rng.choice([2.0, 3.0, 4.0])
    old_first = f"sin (x q * (f {fmt(slots['b1_f'])}) + time)"
    new_first = f"sin (x q * (f {fmt(slots['b1_f'])}) + time * (f {fmt(1.0 / k)}))"
    request = f"Slow the bands down {fmt(k)} times by dividing every time multiplier in the `bands` declaration by {fmt(k)}."
    s = dict(slots, b2_t=round(slots["b2_t"] / k, 3), b3_t=round(slots["b3_t"] / k, 3))
    body = render(s).replace(old_first, new_first, 1)
    return request, body


EDITORS = [
    (slot_edit, 8),
    (vig_edges, 2),
    (palette_offsets, 2),
    (glow_color, 2),
    (band_time_mul, 2),
    (band_neg, 2),
    (warp_swap, 2),
    (warp_add, 2),
    (uniform_add, 2),
    (no_vignette, 2),
    (const_color, 2),
    (bands_faster, 1),
    (bands_slower, 1),
    (palette_gradient_h, 8),
    (palette_gradient_v, 2),
    (palette_gradient_radial, 2),
    (palette_gradient_colors, 6),
    (palette_solid_color, 2),
    (band_pair, 3),
    (natural_swirl_red, 2),
    (natural_slow_blue, 2),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=400)
    ap.add_argument("--valid", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "dataset"))
    args = ap.parse_args()

    # The template must reproduce the canonical shader body byte-for-byte.
    base_lines = BASE_SHADER.read_text().replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(base_lines) and (base_lines[i].strip().startswith("//") or base_lines[i].strip() == ""):
        i += 1
    base_body = "\n".join(base_lines[i:]).strip()
    assert render(DEFAULTS).strip() == base_body, "template does not match repl/ReplShader.fs"

    prompt = json.loads(PROMPT_FILE.read_text())
    editors = [e for e, w in EDITORS for _ in range(w)]

    def make(n: int, seed: int):
        rng = random.Random(seed)
        rows = []
        for _ in range(n):
            slots = random_slots(rng)
            body = render(slots)
            editor = rng.choice(editors)
            request, edited = editor(rng, slots)
            assert edited != body, (editor.__name__, request)
            user = prompt["user"].replace("{{request}}", request).replace("{{code}}", body.rstrip())
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": prompt["system"]},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": "```fsharp\n" + edited + "\n```\n"},
                    ]
                }
            )
        return rows

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = make(args.train, args.seed)
    valid = make(args.valid, args.seed + 1)
    (out / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train) + "\n")
    (out / "valid.jsonl").write_text("\n".join(json.dumps(r) for r in valid) + "\n")
    print(f"wrote {len(train)} train, {len(valid)} valid to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
