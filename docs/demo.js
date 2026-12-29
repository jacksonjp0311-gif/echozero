import { ECHOZERO_SHADERS } from "./shaders_bundle.js";

const STATE_BYTES = 128;
const UNI_BYTES = 64;
const UNI_STRIDE = 256;

const VIEW_META = {
  split_das: { split: 1, refMode: 0, ezView: 0, left: "LEFT: Raw DAS B-Mode (Cyst Clutter + 2z0/3z0 Ghosts)", right: "RIGHT: EchoZero v1.0 Active (<= 1.000 FDA Dose)" },
  split_lf: { split: 1, refMode: 1, ezView: 0, left: "LEFT: Post-Log Lee/Frost (Blurs 0.5mm Calc, Keeps Ghosts)", right: "RIGHT: EchoZero v1.0 Active (<= 1.000 FDA Dose)" },
  full_ez: { split: 0, refMode: 0, ezView: 0, left: "", right: "ECHOZERO v1.0 ACTIVE B-MODE (0.0 MB Neural Weights)" },
  dose_map: { split: 0, refMode: 0, ezView: 2, left: "", right: "ACTIVE FDA DOSE MAP (Gold=3x Valve, Cyan=2x Cyst/Rev, Navy=0x Skip)" },
  slsc_rev: { split: 0, refMode: 0, ezView: 3, left: "", right: "PRE-LOG SLSC PHASE COHERENCE (Crimson=Unfolded Reverb, Gold=Valve)" },
  quad_map: { split: 0, refMode: 0, ezView: 4, left: "", right: "4-QUADRANT ACOUSTIC PHASE PLANE (Cyst / Tissue / Wall / 0.5mm Calc)" },
  err_map: { split: 1, refMode: 0, ezView: 1, left: "LEFT: Raw DAS 15 dB Error vs GT", right: "RIGHT: EchoZero 15 dB Error (Reverb + Clutter Collapsed)" },
};

const canvas = document.getElementById("gpuCanvas");
const canvasBox = document.getElementById("canvasBox");
const tagLeft = document.getElementById("tagLeft");
const tagRight = document.getElementById("tagRight");
const hudDose = document.getElementById("hudDose");
const hudFps = document.getElementById("hudFps");
const hudAdapter = document.getElementById("hudAdapter");
const kvFrame = document.getElementById("kvFrame");
const kvDose = document.getElementById("kvDose");
const kvWake = document.getElementById("kvWake");
const kvBoost2 = document.getElementById("kvBoost2");
const kvSkip = document.getElementById("kvSkip");
const splitSlider = document.getElementById("splitSlider");
const splitVal = document.getElementById("splitVal");
const resSelect = document.getElementById("resSelect");
const btnPlay = document.getElementById("btnPlay");
const btnReset = document.getElementById("btnReset");
const btnReverb = document.getElementById("btnReverb");
const btnClutter = document.getElementById("btnClutter");
const fallback = document.getElementById("fallback");
const fallbackMsg = document.getElementById("fallbackMsg");

window.__echozeroStatus = {
  ready: false,
  error: null,
  version: "1.0.0",
  frameIdx: 0,
  width: 960,
  height: 540,
  fps: 0,
  meanDose: 1.0,
  passFlags: 3,
  viewKey: "split_das",
  adapter: "init",
};

function showFallback(msg) {
  fallback.style.display = "flex";
  fallbackMsg.textContent = msg;
  window.__echozeroStatus.error = msg;
}

async function main() {
  if (!navigator.gpu) {
    showFallback("navigator.gpu is unavailable in this browser. Open in Chrome 113+ or Edge 113+ with WebGPU enabled.");
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    showFallback("No WebGPU GPU adapter found.");
    return;
  }
  const device = await adapter.requestDevice();
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "opaque" });

  let adapterLabel = "WebGPU Hardware GPU";
  try {
    const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
    if (info) {
      adapterLabel = [info.description || info.device || info.vendor || "WebGPU GPU", info.architecture || ""]
        .filter(Boolean)
        .join(" ");
    }
  } catch (_) {}
  hudAdapter.textContent = `Live WebGPU: ${adapterLabel}`;
  window.__echozeroStatus.adapter = adapterLabel;

  const mkMod = (label, code) => device.createShaderModule({ label, code });
  const m0 = mkMod("pass0", ECHOZERO_SHADERS.pass0);
  const m1 = mkMod("pass1", ECHOZERO_SHADERS.pass1);
  const m2 = mkMod("pass2", ECHOZERO_SHADERS.pass2);
  const m3 = mkMod("pass3", ECHOZERO_SHADERS.pass3);
  const m4 = mkMod("pass4", ECHOZERO_SHADERS.pass4);
  const m5 = mkMod("pass5", ECHOZERO_SHADERS.pass5);
  const mPres = mkMod("present", ECHOZERO_SHADERS.present);

  const mkComp = (label, module, entryPoint) =>
    device.createComputePipelineAsync({ label, layout: "auto", compute: { module, entryPoint } });

  const [
    p0Clear,
    p0Budget,
    p1Acquire,
    p2FindZ0,
    p2Unfold,
    p3Temporal,
    p4Aniso,
    p5Viz,
    pPresent,
  ] = await Promise.all([
    mkComp("p0Clear", m0, "main_clear"),
    mkComp("p0Budget", m0, "main_beam_budget"),
    mkComp("p1Acquire", m1, "main"),
    mkComp("p2FindZ0", m2, "main_find_z0"),
    mkComp("p2Unfold", m2, "main_unfold_gate"),
    mkComp("p3Temporal", m3, "main"),
    mkComp("p4Aniso", m4, "main"),
    mkComp("p5Viz", m5, "main"),
    device.createRenderPipelineAsync({
      label: "present",
      layout: "auto",
      vertex: { module: mPres, entryPoint: "vs_main" },
      fragment: { module: mPres, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    }),
  ]);

  let width = 960;
  let height = 540;
  let bufs = null;
  let frameIdx = 0;
  let simTime = 0.0;
  let pSkip = 0.50;
  let playing = true;
  let reverbOn = true;
  let clutterOn = true;
  let passFlags = 3;
  let probeX = 0.0;
  let probeTilt = 0.0;
  let gainDb = 0.0;
  let splitX = 0.5;
  let viewKey = "split_das";
  let stateReadPending = false;
  let lastWake = 0;
  let lastBoost2 = 0;
  let lastDose = 1.0;

  function destroyBufs() {
    if (!bufs) return;
    for (const b of bufs.all) b.destroy();
    bufs = null;
  }

  function allocBufs(w, h) {
    destroyBufs();
    width = w;
    height = h;
    canvas.width = w;
    canvas.height = h;
    window.__echozeroStatus.width = w;
    window.__echozeroStatus.height = h;

    const px = w * h;
    const v4 = px * 16;
    const colBytes = w * 16;
    const ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const mk = (size, usage = ST) => device.createBuffer({ size, usage });

    const uni = mk(UNI_STRIDE * 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const presUni = mk(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const stateBuf = [mk(v4), mk(v4)];
    const stateRef = mk(v4);
    const doseBuf = mk(v4);
    const doseRef = mk(v4);
    const sceneState = mk(STATE_BYTES);
    const stateRead = mk(STATE_BYTES, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const rawIq = mk(v4);
    const rawIqRef = mk(v4);
    const gtBuf = mk(v4);
    const colReverb = mk(colBytes);
    const unfolded = mk(v4);
    const tempBuf = mk(v4);
    const outEz = mk(v4);
    const outRef = mk(v4);

    const all = [
      uni, presUni, stateBuf[0], stateBuf[1], stateRef, doseBuf, doseRef, sceneState,
      stateRead, rawIq, rawIqRef, gtBuf, colReverb, unfolded, tempBuf, outEz, outRef,
    ];

    const uSlot = (s) => ({ buffer: uni, offset: s * UNI_STRIDE, size: UNI_BYTES });
    const mkBg = (pipe, entries) =>
      device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: entries.map(([binding, resource]) => ({
          binding,
          resource: resource.buffer ? resource : { buffer: resource },
        })),
      });

    // Exact per-entry-point auto-layout bindings (strictly <= 4 storage buffers/pass!)
    const bg0Clear = mkBg(p0Clear, [[3, sceneState]]);
    const bg0Budget = [0, 1].map((prv) =>
      mkBg(p0Budget, [[0, uSlot(0)], [1, stateBuf[prv]], [2, doseBuf], [3, sceneState]])
    );
    const bg0BudgetRef = [0, 1].map((prv) =>
      mkBg(p0Budget, [[0, uSlot(1)], [1, stateBuf[prv]], [2, doseRef], [3, sceneState]])
    );
    const bg1Acq = mkBg(p1Acquire, [[0, uSlot(0)], [1, doseBuf], [2, rawIq], [3, gtBuf]]);
    const bg1AcqRef = mkBg(p1Acquire, [[0, uSlot(1)], [1, doseRef], [2, rawIqRef], [3, gtBuf]]);
    const bg2Z0 = mkBg(p2FindZ0, [[0, uSlot(0)], [1, rawIq], [2, colReverb]]);
    const bg2Unf = mkBg(p2Unfold, [[0, uSlot(0)], [1, rawIq], [2, colReverb], [3, unfolded]]);
    const bg3Tmp = [0, 1].map((prv) =>
      mkBg(p3Temporal, [[0, uSlot(0)], [1, unfolded], [2, stateBuf[prv]], [3, rawIq], [4, tempBuf]])
    );
    const bg4Ez = [0, 1].map((cur) =>
      mkBg(p4Aniso, [[0, uSlot(0)], [1, tempBuf], [2, rawIq], [3, stateBuf[1 - cur]], [4, stateBuf[cur]]])
    );
    const bg4Ref = [0, 1].map((cur) =>
      mkBg(p4Aniso, [[0, uSlot(1)], [1, tempBuf], [2, rawIqRef], [3, stateBuf[1 - cur]], [4, stateRef]])
    );
    const bg5Ez = [0, 1].map((cur) =>
      mkBg(p5Viz, [[0, uSlot(0)], [1, stateBuf[cur]], [2, gtBuf], [3, doseBuf], [4, outEz]])
    );
    const bg5Ref = mkBg(p5Viz, [[0, uSlot(1)], [1, stateRef], [2, gtBuf], [3, doseRef], [4, outRef]]);
    const bgPres = mkBg(pPresent, [[0, presUni], [1, outEz], [2, outRef]]);

    bufs = {
      all, uni, presUni, sceneState, stateRead,
      bg0Clear, bg0Budget, bg0BudgetRef, bg1Acq, bg1AcqRef, bg2Z0, bg2Unf, bg3Tmp,
      bg4Ez, bg4Ref, bg5Ez, bg5Ref, bgPres,
    };
    frameIdx = 0;
    simTime = 0.0;
    pSkip = 0.50;
    stateReadPending = false;
  }

  function writeUniformSlot(slot, mode, viewMode, dtStep) {
    const ab = new ArrayBuffer(UNI_BYTES);
    const dv = new DataView(ab);
    dv.setUint32(0, width, true);
    dv.setUint32(4, height, true);
    dv.setUint32(8, frameIdx, true);
    dv.setUint32(12, mode, true);
    dv.setFloat32(16, simTime, true);
    dv.setFloat32(20, dtStep, true);
    dv.setFloat32(24, pSkip, true);
    dv.setUint32(28, viewMode, true);
    dv.setFloat32(32, probeX, true);
    dv.setFloat32(36, probeTilt, true);
    dv.setFloat32(40, gainDb, true);
    dv.setFloat32(44, splitX, true);
    dv.setUint32(48, passFlags, true);
    device.queue.writeBuffer(bufs.uni, slot * UNI_STRIDE, ab);
  }

  function updateTags() {
    const m = VIEW_META[viewKey];
    if (m.split) {
      tagLeft.style.display = "block";
      tagLeft.textContent = m.left;
    } else {
      tagLeft.style.display = "none";
    }
    tagRight.textContent = m.right;
  }

  function syncFlags() {
    passFlags = (reverbOn ? 1 : 0) | (clutterOn ? 2 : 0);
    window.__echozeroStatus.passFlags = passFlags;
    btnReverb.classList.toggle("on", reverbOn);
    btnReverb.textContent = reverbOn ? "2z0/3z0 Ghosts: ON" : "2z0/3z0 Ghosts: OFF";
    btnClutter.classList.toggle("on", clutterOn);
    btnClutter.textContent = clutterOn ? "Cyst Clutter: ON" : "Cyst Clutter: OFF";
  }

  btnReverb.addEventListener("click", () => { reverbOn = !reverbOn; syncFlags(); });
  btnClutter.addEventListener("click", () => { clutterOn = !clutterOn; syncFlags(); });

  document.getElementById("viewBtns").addEventListener("click", (e) => {
    const btn = e.target.closest("button.mode-btn");
    if (!btn) return;
    document.querySelectorAll("button.mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    viewKey = btn.dataset.view;
    window.__echozeroStatus.viewKey = viewKey;
    updateTags();
  });

  splitSlider.addEventListener("input", () => {
    splitX = Number(splitSlider.value) / 100.0;
    splitVal.textContent = `${splitSlider.value}%`;
  });

  resSelect.addEventListener("change", () => {
    const [rw, rh] = resSelect.value.split("x").map(Number);
    allocBufs(rw, rh);
  });

  btnPlay.addEventListener("click", () => {
    playing = !playing;
    btnPlay.textContent = playing ? "Pause Heart" : "Resume Heart";
  });

  btnReset.addEventListener("click", () => {
    probeX = 0.0;
    probeTilt = 0.0;
    gainDb = 0.0;
    simTime = 0.0;
    frameIdx = 0;
  });

  let dragging = false;
  let lastMx = 0;
  let lastMy = 0;
  canvasBox.addEventListener("pointerdown", (e) => {
    dragging = true;
    lastMx = e.clientX;
    lastMy = e.clientY;
    canvasBox.setPointerCapture(e.pointerId);
  });
  canvasBox.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastMx;
    const dy = e.clientY - lastMy;
    lastMx = e.clientX;
    lastMy = e.clientY;
    probeX = Math.max(-14.0, Math.min(14.0, probeX - dx * 0.06));
    probeTilt = Math.max(-0.18, Math.min(0.18, probeTilt + dy * 0.0012));
  });
  canvasBox.addEventListener("pointerup", () => { dragging = false; });
  canvasBox.addEventListener("wheel", (e) => {
    e.preventDefault();
    gainDb = Math.max(-10.0, Math.min(12.0, gainDb - e.deltaY * 0.01));
  }, { passive: false });

  allocBufs(960, 540);
  syncFlags();
  updateTags();
  window.__echozeroStatus.ready = true;

  let fpsFrames = 0;
  let fpsT0 = performance.now();

  function tick() {
    const dtStep = playing ? 0.14 : 0.0;
    if (playing) {
      simTime += dtStep;
    }

    const vm = VIEW_META[viewKey];
    const cur = frameIdx & 1;
    const prv = 1 - cur;
    const wx = Math.ceil(width / 8);
    const wy = Math.ceil(height / 8);
    const wc = Math.ceil(width / 64);

    writeUniformSlot(0, 4, vm.ezView, dtStep);
    if (vm.split) {
      writeUniformSlot(1, vm.refMode, vm.ezView === 1 ? 1 : 0, dtStep);
    }

    const presAb = new ArrayBuffer(32);
    const pdv = new DataView(presAb);
    pdv.setUint32(0, width, true);
    pdv.setUint32(4, height, true);
    pdv.setUint32(8, vm.split, true);
    pdv.setFloat32(16, splitX, true);
    device.queue.writeBuffer(bufs.presUni, 0, presAb);

    const enc = device.createCommandEncoder();
    const runC = (pipe, bg, x, y) => {
      const cp = enc.beginComputePass();
      cp.setPipeline(pipe);
      cp.setBindGroup(0, bg);
      cp.dispatchWorkgroups(x, y, 1);
      cp.end();
    };

    // If split mode, render fair 1.000-dose baseline into rawIqRef/stateRef first (keeps sceneState clean!)
    if (vm.split) {
      runC(p0Clear, bufs.bg0Clear, 1, 1);
      runC(p0Budget, bufs.bg0BudgetRef[prv], wx, wy);
      runC(p1Acquire, bufs.bg1AcqRef, wx, wy);
      runC(p4Aniso, bufs.bg4Ref[cur], wx, wy);
      runC(p5Viz, bufs.bg5Ref, wx, wy);
    }

    // EchoZero Active Closed-Loop (strict <= 1.000 FDA acoustic dose)
    runC(p0Clear, bufs.bg0Clear, 1, 1);
    runC(p0Budget, bufs.bg0Budget[prv], wx, wy);
    runC(p1Acquire, bufs.bg1Acq, wx, wy);
    runC(p2FindZ0, bufs.bg2Z0, wc, 1);
    runC(p2Unfold, bufs.bg2Unf, wx, wy);
    runC(p3Temporal, bufs.bg3Tmp[prv], wx, wy);
    runC(p4Aniso, bufs.bg4Ez[cur], wx, wy);
    runC(p5Viz, bufs.bg5Ez[cur], wx, wy);

    const doReadState = !stateReadPending && (frameIdx % 4 === 0);
    if (doReadState) {
      enc.copyBufferToBuffer(bufs.sceneState, 0, bufs.stateRead, 0, STATE_BYTES);
    }

    const texView = ctx.getCurrentTexture().createView();
    const rp = enc.beginRenderPass({
      colorAttachments: [{
        view: texView,
        loadOp: "clear",
        storeOp: "store",
        clearValue: { r: 0.01, g: 0.02, b: 0.05, a: 1.0 },
      }],
    });
    rp.setPipeline(pPresent);
    rp.setBindGroup(0, bufs.bgPres);
    rp.draw(3, 1, 0, 0);
    rp.end();

    device.queue.submit([enc.finish()]);

    if (doReadState) {
      stateReadPending = true;
      const sr = bufs.stateRead;
      const pxTot = width * height;
      sr.mapAsync(GPUMapMode.READ).then(() => {
        if (!bufs || bufs.stateRead !== sr) return;
        const arr = new Uint32Array(sr.getMappedRange());
        const totD = arr[0];
        lastWake = arr[1];
        lastBoost2 = arr[2];
        const calm = arr[3];
        sr.unmap();
        stateReadPending = false;
        lastDose = totD / Math.max(1, pxTot);
        if (calm > 100) {
          const ff = (2.0 * lastWake + 1.0 * lastBoost2) / calm;
          pSkip = Math.max(0.10, Math.min(0.96, 0.55 * (pSkip + 2.20 * (lastDose - 0.935)) + 0.45 * (ff * 1.35)));
        }
        hudDose.textContent = `${lastDose.toFixed(4)} MI`;
        kvDose.textContent = lastDose.toFixed(4);
        kvWake.textContent = String(lastWake);
        kvBoost2.textContent = String(lastBoost2);
        kvSkip.textContent = pSkip.toFixed(3);
        window.__echozeroStatus.meanDose = Number(lastDose.toFixed(4));
      }).catch(() => {
        stateReadPending = false;
      });
    }

    frameIdx += 1;
    kvFrame.textContent = String(frameIdx);
    window.__echozeroStatus.frameIdx = frameIdx;

    fpsFrames += 1;
    const now = performance.now();
    if (now - fpsT0 >= 500) {
      const fps = (fpsFrames * 1000) / (now - fpsT0);
      hudFps.textContent = `${fps.toFixed(0)} FPS`;
      window.__echozeroStatus.fps = Number(fps.toFixed(1));
      fpsFrames = 0;
      fpsT0 = now;
    }

    requestAnimationFrame(tick);
  }

  requestAnimationFrame(tick);
}

main().catch((err) => showFallback(`WebGPU runtime error: ${err && err.message ? err.message : String(err)}`));
