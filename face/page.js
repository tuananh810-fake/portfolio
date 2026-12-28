(() => {
  "use strict";
  const T = window.TinyFace, THRESHOLD = 0.242;
  const $ = (id) => document.getElementById(id);
  const faces = { A: null, B: null };
  let meta, model, reference, finder, camSlot = null, stream = null;

  /* ---- chart: 128 bars up, 128 bars down ---- */
  const bars = { top: [], bottom: [] };
  function buildChart() {
    const make = (cls, x) => {
      const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      r.setAttribute("x", x * 8 + 1); r.setAttribute("width", 6); r.setAttribute("class", cls);
      $("chart").appendChild(r);
      return r;
    };
    for (let i = 0; i < 128; i++) { bars.top.push(make("ref", i)); bars.bottom.push(make("sim", i)); }
  }
  function draw(a, b) {
    const peak = Math.max(...Array.from(a, Math.abs), ...Array.from(b, Math.abs)) || 1;
    for (let i = 0; i < 128; i++) {
      const up = Math.max(1, (Math.abs(a[i]) / peak) * 96), down = Math.max(1, (Math.abs(b[i]) / peak) * 96);
      const agree = a[i] * b[i] >= 0;
      bars.top[i].setAttribute("y", 98 - up); bars.top[i].setAttribute("height", up);
      bars.bottom[i].setAttribute("y", 102); bars.bottom[i].setAttribute("height", down);
      bars.top[i].classList.toggle("off", !agree); bars.bottom[i].classList.toggle("off", !agree);
    }
  }
  const blank = new Float64Array(128);

  /* ---- find and straighten the face ---- */
  function loadScript(src) {
    return new Promise((ok, fail) => {
      const s = document.createElement("script");
      s.src = src; s.onload = ok; s.onerror = () => fail(new Error("load"));
      document.head.appendChild(s);
    });
  }
  function loadFinder() {
    if (!finder) {
      finder = loadScript("./vendor/face-api.js").then(async () => {
        await window.faceapi.tf.ready();
        await window.faceapi.nets.tinyFaceDetector.loadFromUri("./vendor");
        await window.faceapi.nets.faceLandmark68TinyNet.loadFromUri("./vendor");
      });
      finder.catch(() => { finder = null; });
    }
    return finder;
  }
  function canvasOf(source, w, h) {
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(w)); c.height = Math.max(1, Math.round(h));
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingQuality = "high";
    g.drawImage(source, 0, 0, c.width, c.height);
    return c;
  }
  async function findFace(canvas) {
    const api = window.faceapi;
    for (const inputSize of [416, 608, 224]) {
      const found = await api.detectAllFaces(canvas, new api.TinyFaceDetectorOptions({ inputSize, scoreThreshold: 0.4 })).withFaceLandmarks(true);
      if (found.length) return found.sort((p, q) => q.detection.box.area - p.detection.box.area);
    }
    return [];
  }
  const middle = (points) => [points.reduce((s, p) => s + p.x, 0) / points.length, points.reduce((s, p) => s + p.y, 0) / points.length];
  function straighten(canvas, landmarks) {
    const p = landmarks.positions;
    let points = [middle(p.slice(36, 42)), middle(p.slice(42, 48)), [p[30].x, p[30].y], [p[48].x, p[48].y], [p[54].x, p[54].y]];
    let m = T.similarityTransform(points, T.FACE_POINTS);
    while (Math.hypot(m[0], m[1]) < 0.5) {
      canvas = canvasOf(canvas, canvas.width / 2, canvas.height / 2);
      points = points.map(([x, y]) => [x / 2, y / 2]);
      m = T.similarityTransform(points, T.FACE_POINTS);
    }
    const out = document.createElement("canvas");
    out.width = out.height = 112;
    const g = out.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingQuality = "high";
    g.setTransform(...m);
    g.drawImage(canvas, 0, 0);
    return T.shrink(g.getImageData(0, 0, 112, 112).data);
  }

  /* ---- one photo ---- */
  async function usePhoto(key, source) {
    const slot = $("slot" + key), status = slot.querySelector(".status");
    const say = (text, bad) => { status.textContent = text; status.classList.toggle("bad", Boolean(bad)); };
    faces[key] = null;
    slot.classList.add("busy");
    say("Looking for a face…");
    try {
      let bitmap;
      try { bitmap = source instanceof Blob ? await createImageBitmap(source) : source; }
      catch { say("This file is not a photo the browser can open. Try a JPG or PNG.", true); return; }
      const w = bitmap.width || bitmap.videoWidth, h = bitmap.height || bitmap.videoHeight;
      const fit = Math.min(1, 1600 / Math.max(w, h));
      const canvas = canvasOf(bitmap, w * fit, h * fit);
      try { await Promise.all([loadFinder(), ready]); }
      catch { say("Could not load the face finder. Check your connection and try again.", true); return; }
      const found = await findFace(canvas);
      if (!found.length) { say("No face found. Try a photo taken from the front, with the whole face showing.", true); return; }
      const crop = straighten(canvas, found[0].landmarks);
      const small = document.createElement("canvas");
      small.width = small.height = 64;
      small.getContext("2d").putImageData(new ImageData(crop, 64, 64), 0, 0);
      const g = slot.querySelector("canvas").getContext("2d");
      g.imageSmoothingEnabled = false;
      g.drawImage(small, 0, 0, 224, 224);
      const start = performance.now();
      faces[key] = T.embed(model, crop);
      const ms = Math.round(performance.now() - start);
      say(`${found.length > 1 ? `Found ${found.length} faces, used the largest. ` : ""}This is the 64 by 64 picture the model sees. It took ${ms} ms.`);
    } finally {
      slot.classList.remove("busy");
      show();
    }
  }

  function show() {
    const { A, B } = faces, verdict = $("verdict"), reason = $("reason");
    verdict.className = "verdict";
    $("scale").hidden = !(A && B);
    if (!A && !B) { idle(); return; }
    if (!(A && B)) {
      verdict.textContent = "One face ready. Add the other photo.";
      reason.textContent = "";
      draw(A || blank, B || blank);
      $("legend").textContent = "These 128 numbers are all the model keeps from the photo.";
      return;
    }
    const score = T.similarity(A, B), same = score >= THRESHOLD, close = Math.abs(score - THRESHOLD) < 0.08;
    verdict.textContent = same ? "Same person" : "Different people";
    verdict.classList.add(same ? "yes" : "no");
    reason.textContent = `Score ${score.toFixed(3)}. The line is 0.242.${close ? " This one is close to the line, so do not trust it much." : ""}`;
    $("mark").style.left = `${Math.min(100, Math.max(0, ((score + 0.2) / 1.2) * 100))}%`;
    draw(A, B);
    $("legend").textContent = "Top: the first face. Bottom: the second face. Solid bars agree, pale bars pull in opposite directions.";
  }

  function idle() {
    const out = T.run(model, reference);
    draw(out, meta.final);
    $("verdict").textContent = "Add two photos to compare.";
    $("reason").textContent = "";
    $("legend").textContent = "For now, the chart shows a stored test face. Top: this page. Bottom: the original Python model. They match on all 128 numbers.";
  }

  /* ---- camera ---- */
  function stopCamera() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  async function openCamera(key) {
    camSlot = key;
    $("camNote").textContent = "";
    $("snap").disabled = true;
    $("cam").showModal();
    try {
      const s = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 } }, audio: false });
      if (!$("cam").open) { s.getTracks().forEach((t) => t.stop()); return; }
      stream = s;
      $("cam").querySelector("video").srcObject = s;
      $("snap").disabled = false;
    } catch {
      $("camNote").textContent = "The camera is not available. Allow it in your browser, or choose a photo instead.";
    }
  }
  $("cam").addEventListener("close", stopCamera);
  $("camClose").addEventListener("click", () => $("cam").close());
  $("snap").addEventListener("click", () => {
    const v = $("cam").querySelector("video");
    if (!v.videoWidth) return;
    const shot = canvasOf(v, v.videoWidth, v.videoHeight);
    $("cam").close();
    usePhoto(camSlot, shot);
  });

  for (const key of ["A", "B"]) {
    const slot = $("slot" + key), input = slot.querySelector("input");
    input.addEventListener("change", () => { if (input.files[0]) usePhoto(key, input.files[0]); input.value = ""; });
    slot.querySelector(".camera").addEventListener("click", () => openCamera(key));
    slot.addEventListener("dragover", (e) => e.preventDefault());
    slot.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) usePhoto(key, e.dataTransfer.files[0]); });
  }

  $("verify").addEventListener("click", async () => {
    const out = $("verifyResult");
    out.classList.remove("fail");
    try { await ready; } catch { out.textContent = "The model did not load. Reload the page."; return; }
    let layers = 0;
    const start = performance.now();
    const final = T.run(model, reference, (name, values) => { if (T.crc32(values) === meta.crc[name]) layers++; });
    const ms = Math.round(performance.now() - start);
    const numbers = meta.final.filter((n, i) => n === final[i]).length, total = meta.order.length;
    out.textContent = `${layers} of ${total} results and ${numbers} of 128 final numbers match. ${ms} ms.`;
    out.classList.toggle("fail", layers !== total || numbers !== 128);
  });

  buildChart();
  const get = async (url, kind) => { const r = await fetch(url); if (!r.ok) throw new Error(url); return r[kind](); };
  const ready = Promise.all([get("./model.json?v=1", "json"), get("./model.bin?v=1", "arrayBuffer"), get("./reference.bin?v=1", "arrayBuffer")]).then(([m, w, x]) => {
    meta = m; model = T.parseModel(m, w); reference = new Int8Array(x);
  });
  ready.then(show, () => { $("verdict").textContent = "The model did not load. Reload the page."; });
})();
