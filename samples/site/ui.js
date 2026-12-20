// Shared demo chrome, loaded by every demo page before its own module:
//   - a bottom-right navigation menu listing all demos (current one shown on
//     the button) and the docs link, so the pages never disagree;
//   - a compact FPS / GPU-load HUD in the top-left: the fps counter comes from
//     frame timing, the plot from GPU submit-to-completion latency measured
//     by patching the device queue, with frame time as startup fallback;
//   - the `h` key toggles the no-UI mode (chrome, demo HUD and lil-gui panel).

const demos = [
  { file: "index.html", label: "Waterfall" },
  { file: "ocean.html", label: "Ocean cube" },
  { file: "flower.html", label: "Flower" },
  { file: "lsystem.html", label: "L-system" },
  { file: "raytrace.html", label: "Ray tracer" },
  { file: "starry.html", label: "Starry night" },
  { file: "repl.html", label: "Live repl" },
];

const lastSegment = location.pathname.split("/").filter(Boolean).pop() || "";
const here = (lastSegment === "" || lastSegment === "demos") ? "index.html" : lastSegment;

function installStyle() {
  const style = document.createElement("style");
  style.textContent = `
    #demo-nav {
      position: fixed; right: 12px; bottom: 10px; z-index: 20;
      font: 12px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #dfe9f2;
    }
    #demo-nav summary {
      display: flex; align-items: center; gap: 6px; cursor: pointer;
      list-style: none; padding: 4px 10px; border-radius: 999px;
      background: rgba(8, 12, 16, .62);
      border: 1px solid rgba(255, 255, 255, .14);
      backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    }
    #demo-nav summary::-webkit-details-marker { display: none; }
    #demo-nav summary .chev { opacity: .6; font-size: 10px; }
    #demo-nav[open] summary { border-color: rgba(255, 255, 255, .3); }
    #demo-nav .menu {
      position: absolute; right: 0; bottom: calc(100% + 6px);
      display: flex; flex-direction: column; min-width: 150px;
      padding: 6px; border-radius: 10px;
      background: rgba(8, 12, 16, .92);
      border: 1px solid rgba(255, 255, 255, .14);
      backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    }
    #demo-nav .menu a {
      padding: 4px 8px; border-radius: 6px; text-decoration: none;
      color: #bcd6ea; opacity: .85; white-space: nowrap;
    }
    #demo-nav .menu a:hover { opacity: 1; color: #fff; background: rgba(255, 255, 255, .07); }
    #demo-nav .menu a.current { color: #fff; font-weight: 600; opacity: 1; }
    #demo-nav .menu .docs { margin-top: 4px; border-top: 1px solid rgba(255, 255, 255, .1); border-radius: 0 0 6px 6px; }
    body.no-ui #demo-nav, body.no-ui #demo-license, body.no-ui #perf-hud, body.no-ui #hud, body.no-ui .lil-gui {
      display: none !important;
    }
    #demo-license {
      position: fixed; left: 50%; bottom: 10px; transform: translateX(-50%);
      z-index: 20; padding: 4px 9px; border-radius: 999px;
      font: 11px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #cfe3f2; background: rgba(8, 12, 16, .62);
      border: 1px solid rgba(255, 255, 255, .14); white-space: nowrap;
      text-decoration: none; backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    }
    #demo-license:hover { color: #fff; border-color: rgba(255, 255, 255, .3); }
    #perf-hud {
      position: fixed; left: 12px; top: 10px; z-index: 20;
      display: flex; align-items: center; gap: 8px;
      padding: 4px 8px; border-radius: 8px;
      font: 11px/1.3 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #cfe3f2; background: rgba(8, 12, 16, .55);
      border: 1px solid rgba(255, 255, 255, .12);
      backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
      pointer-events: none;
    }
    #perf-hud canvas { display: block; width: 84px; height: 18px; }
    #perf-hud .fps { min-width: 52px; text-align: right; }
    /* Pages with a top toolbar (the repl) dock the HUD over their canvas. */
    #perf-hud.docked { position: absolute; left: 12px; top: 12px; }
  `;
  document.head.appendChild(style);
}

function installNav() {
  const nav = document.createElement("details");
  nav.id = "demo-nav";
  nav.setAttribute("aria-label", "Demos");
  const current = demos.find((d) => d.file === here);
  const label = current ? current.label : "Demos";
  const links = demos
    .map((d) => `<a href="./${d.file}"${d.file === here ? ' class="current"' : ""}>${d.label}</a>`)
    .join("");
  nav.innerHTML = `<summary>${label}<span class="chev">▾</span></summary>` +
    `<div class="menu">${links}<a class="docs" href="../index.html">Docs</a></div>`;
  document.body.appendChild(nav);
  document.addEventListener("click", (e) => {
    if (!nav.contains(e.target)) nav.removeAttribute("open");
  });
}

function installLicense() {
  const license = document.createElement("a");
  license.id = "demo-license";
  license.href = "../LICENSE-CC-BY-4.0";
  license.rel = "license";
  license.textContent = "© François-David Collin · CC BY 4.0";
  license.title = "Site content licensed under Creative Commons Attribution 4.0 International";
  document.body.appendChild(license);
}

function installPerfHud() {
  const hud = document.createElement("div");
  hud.id = "perf-hud";
  hud.innerHTML = `<span class="fps">-- fps</span><canvas width="168" height="36"></canvas>`;
  const dock = document.getElementById("hud-host");
  if (dock) {
    hud.classList.add("docked");
    dock.appendChild(hud);
  } else {
    document.body.appendChild(hud);
  }

  const fpsEl = hud.querySelector(".fps");
  const canvas = hud.querySelector("canvas");
  const g = canvas.getContext("2d");
  const N = 84;
  const frameSamples = new Float32Array(N);
  const gpuSamples = new Float32Array(N);
  let frameHead = 0;
  let gpuHead = 0;
  let gpuActive = false;
  let frames = 0;
  let windowStart = performance.now();
  let last = windowStart;

  // GPU load: time from queue.submit to onSubmittedWorkDone resolution. The
  // patch is installed before the demo module runs, so every demo is covered
  // without modifying its code. Several submits per frame give several
  // samples; the plot shows the load over time, not one value per frame.
  function installGpuMeter() {
    if (!navigator.gpu || !GPUAdapter.prototype.requestDevice ||
        typeof GPUQueue === "undefined" || !GPUQueue.prototype.submit) return;
    const queueDevices = new WeakMap();
    const originalRequestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      const device = await originalRequestDevice.apply(this, args);
      queueDevices.set(device.queue, device);
      return device;
    };
    const originalSubmit = GPUQueue.prototype.submit;
    GPUQueue.prototype.submit = function (buffers) {
      const device = queueDevices.get(this);
      const t0 = performance.now();
      const result = originalSubmit.call(this, buffers);
      // Chrome 159 exposes onSubmittedWorkDone on GPUQueue; older versions
      // expose it on GPUDevice.
      const done = typeof this.onSubmittedWorkDone === "function"
        ? this.onSubmittedWorkDone()
        : device && typeof device.onSubmittedWorkDone === "function"
          ? device.onSubmittedWorkDone()
          : null;
      if (done && typeof done.then === "function") {
        done.then(() => {
          gpuSamples[gpuHead] = performance.now() - t0;
          gpuHead = (gpuHead + 1) % N;
          gpuActive = true;
          hud.dataset.gpuLoad = "1";
        }).catch(() => {});
      }
      return result;
    };
  }
  installGpuMeter();

  function draw(samples, head) {
    g.clearRect(0, 0, canvas.width, canvas.height);
    g.fillStyle = "rgba(255, 255, 255, .06)";
    g.fillRect(0, 0, canvas.width, canvas.height);
    g.beginPath();
    for (let i = 0; i < N; i++) {
      const v = samples[(head + i) % N];
      const x = (i / (N - 1)) * canvas.width;
      const y = canvas.height - Math.min(1, v / 33.3) * (canvas.height - 2) - 1;
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    }
    g.strokeStyle = "rgba(120, 220, 170, .95)";
    g.lineWidth = 2;
    g.stroke();
  }

  function tick(now) {
    const dt = now - last;
    last = now;
    frameSamples[frameHead] = dt;
    frameHead = (frameHead + 1) % N;
    frames++;

    if (now - windowStart >= 500) {
      fpsEl.textContent = `${Math.round((frames * 1000) / (now - windowStart))} fps`;
      frames = 0;
      windowStart = now;
    }

    draw(gpuActive ? gpuSamples : frameSamples, gpuActive ? gpuHead : frameHead);
    requestAnimationFrame(tick);
  }

  requestAnimationFrame(tick);
}

function installNoUiShortcut() {
  window.addEventListener("keydown", (e) => {
    if (e.key !== "h" && e.key !== "H") return;
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" ||
              t.tagName === "SELECT" || t.isContentEditable)) return;
    document.body.classList.toggle("no-ui");
  });
}

installStyle();
installNav();
installLicense();
installPerfHud();
installNoUiShortcut();
