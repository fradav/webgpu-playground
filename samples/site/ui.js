// Shared demo chrome, loaded by every demo page before its own module:
//   - a single bottom-right navigation bar with all demos (current one
//     highlighted) and the docs link, so the pages never disagree;
//   - a compact FPS / frame-time HUD in the top-left.

const demos = [
  { file: "index.html", label: "Waterfall" },
  { file: "ocean.html", label: "Ocean cube" },
  { file: "flower.html", label: "Flower" },
  { file: "lsystem.html", label: "L-system" },
  { file: "raytrace.html", label: "Ray tracer" },
  { file: "starry.html", label: "Starry night" },
  { file: "poststack.html", label: "Poststack" },
];

const lastSegment = location.pathname.split("/").filter(Boolean).pop() || "";
const here = (lastSegment === "" || lastSegment === "demos") ? "index.html" : lastSegment;

function installStyle() {
  const style = document.createElement("style");
  style.textContent = `
    #demo-nav {
      position: fixed; right: 12px; bottom: 10px; z-index: 20;
      display: flex; align-items: center;
      padding: 4px 8px; border-radius: 999px;
      font: 12px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #dfe9f2; background: rgba(8, 12, 16, .62);
      border: 1px solid rgba(255, 255, 255, .14);
      backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
      white-space: nowrap;
    }
    #demo-nav a, #demo-nav .current { padding: 0 5px; text-decoration: none; }
    #demo-nav a { color: #bcd6ea; opacity: .78; }
    #demo-nav a:hover { opacity: 1; color: #fff; }
    #demo-nav .current { color: #fff; font-weight: 600; opacity: 1; }
    #demo-nav .sep { opacity: .28; }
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
  `;
  document.head.appendChild(style);
}

function installNav() {
  const nav = document.createElement("nav");
  nav.id = "demo-nav";
  nav.setAttribute("aria-label", "Demos");
  const items = demos.map((d) =>
    d.file === here
      ? `<span class="current">${d.label}</span>`
      : `<a href="./${d.file}">${d.label}</a>`
  );
  items.push(`<a href="../index.html">Docs</a>`);
  nav.innerHTML = items.join(`<span class="sep">·</span>`);
  document.body.appendChild(nav);
}

function installPerfHud() {
  const hud = document.createElement("div");
  hud.id = "perf-hud";
  hud.innerHTML = `<span class="fps">-- fps</span><canvas width="168" height="36"></canvas>`;
  document.body.appendChild(hud);

  const fpsEl = hud.querySelector(".fps");
  const canvas = hud.querySelector("canvas");
  const g = canvas.getContext("2d");
  const N = 84;
  const samples = new Float32Array(N);
  let head = 0;
  let frames = 0;
  let windowStart = performance.now();
  let last = windowStart;

  function tick(now) {
    const dt = now - last;
    last = now;
    samples[head] = dt;
    head = (head + 1) % N;
    frames++;

    if (now - windowStart >= 500) {
      fpsEl.textContent = `${Math.round((frames * 1000) / (now - windowStart))} fps`;
      frames = 0;
      windowStart = now;
    }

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

    requestAnimationFrame(tick);
  }

  requestAnimationFrame(tick);
}

installStyle();
installNav();
installPerfHud();
