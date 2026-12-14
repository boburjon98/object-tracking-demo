const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const statusEl = document.getElementById("status");
const ctx = canvas.getContext("2d");
let model;
let nextId = 1;
let tracks = [];

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]);
  const y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union <= 0 ? 0 : inter / union;
}

function updateTracks(dets) {
  const matched = new Set();
  const next = [];
  for (const t of tracks) {
    let best = -1;
    let bestIou = 0.3;
    for (let i = 0; i < dets.length; i++) {
      if (matched.has(i)) continue;
      if (dets[i].class !== t.cls) continue;
      const score = iou(t.bbox, dets[i].bbox);
      if (score > bestIou) {
        bestIou = score;
        best = i;
      }
    }
    if (best >= 0) {
      matched.add(best);
      next.push({
        id: t.id,
        cls: dets[best].class,
        bbox: dets[best].bbox,
        miss: 0,
      });
    } else if (t.miss < 8) {
      next.push({ ...t, miss: t.miss + 1 });
    }
  }
  for (let i = 0; i < dets.length; i++) {
    if (matched.has(i)) continue;
    next.push({
      id: nextId++,
      cls: dets[i].class,
      bbox: dets[i].bbox,
      miss: 0,
    });
  }
  tracks = next;
}

function draw() {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 2;
  ctx.font = "15px sans-serif";
  for (const t of tracks) {
    if (t.miss) continue;
    const [x, y, w, h] = t.bbox;
    ctx.strokeStyle = "#80ed99";
    ctx.fillStyle = "#80ed99";
    ctx.strokeRect(x, y, w, h);
    const label = `#${t.id} ${t.cls}`;
    ctx.fillRect(x, Math.max(0, y - 20), ctx.measureText(label).width + 8, 20);
    ctx.fillStyle = "#0c0f12";
    ctx.fillText(label, x + 4, Math.max(14, y - 5));
  }
}

async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "environment" },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
}

async function loop() {
  const dets = await model.detect(video);
  updateTracks(dets);
  draw();
  const live = tracks.filter((t) => !t.miss).length;
  statusEl.textContent = `${live} tracked · ${tracks.length} active IDs`;
  requestAnimationFrame(loop);
}

async function main() {
  try {
    statusEl.textContent = "Loading COCO-SSD…";
    model = await cocoSsd.load({ base: "lite_mobilenet_v2" });
    await setupCamera();
    loop();
  } catch (err) {
    statusEl.textContent = "Failed — localhost/HTTPS + camera needed";
    console.error(err);
  }
}

main();
