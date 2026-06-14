// YOLO Камера — распознавание объектов на устройстве через onnxruntime-web.
// Модель: YOLOv8n (вход 1x3x640x640, выход [1, 84, 8400]).

const MODEL_URL = "./yolov8n.onnx";
const INPUT_SIZE = 640;
const CONF_THRESHOLD = 0.35;   // порог уверенности
const IOU_THRESHOLD = 0.45;    // порог для подавления дубликатов (NMS)

const COCO_CLASSES = [
  "человек","велосипед","машина","мотоцикл","самолёт","автобус","поезд","грузовик","лодка","светофор",
  "пожарный гидрант","знак стоп","паркомат","скамейка","птица","кошка","собака","лошадь","овца","корова",
  "слон","медведь","зебра","жираф","рюкзак","зонт","сумка","галстук","чемодан","фрисби",
  "лыжи","сноуборд","мяч","воздушный змей","бита","перчатка","скейтборд","сёрф","ракетка","бутылка",
  "бокал","чашка","вилка","нож","ложка","миска","банан","яблоко","сэндвич","апельсин",
  "брокколи","морковь","хот-дог","пицца","пончик","торт","стул","диван","растение","кровать",
  "стол","туалет","телевизор","ноутбук","мышь","пульт","клавиатура","телефон","микроволновка","духовка",
  "тостер","раковина","холодильник","книга","часы","ваза","ножницы","плюшевый мишка","фен","зубная щётка"
];

// Стабильный цвет для каждого класса
const COLORS = COCO_CLASSES.map((_, i) => {
  const h = (i * 47) % 360;
  return `hsl(${h}, 85%, 55%)`;
});

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const startScreen = document.getElementById("start-screen");
const startBtn = document.getElementById("start-btn");
const statusEl = document.getElementById("status");
const fpsEl = document.getElementById("fps");
const backendEl = document.getElementById("backend");

let session = null;
let running = false;
let inferring = false;
let lastTime = performance.now();
let fpsSmooth = 0;

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

function setStatus(msg) {
  statusEl.textContent = msg;
}

async function loadModel() {
  setStatus("Загрузка модели…");
  const providers = [];
  // WebGPU (A19 Pro) — самый быстрый; при отсутствии откатываемся на WASM.
  if (navigator.gpu) providers.push("webgpu");
  providers.push("wasm");

  try {
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: providers,
      graphOptimizationLevel: "all",
    });
    backendEl.textContent = navigator.gpu ? "webgpu" : "wasm";
  } catch (e) {
    // Если webgpu не сработал — пробуем чистый wasm.
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    backendEl.textContent = "wasm";
  }
}

async function startCamera() {
  setStatus("Запрос доступа к камере…");
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: { ideal: "environment" },
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
}

function resizeOverlay() {
  // canvas в пикселях видео, отрисовка растягивается CSS как у video (object-fit: cover)
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
}

// Letterbox: вписываем кадр в квадрат 640x640 с сохранением пропорций.
const preCanvas = document.createElement("canvas");
preCanvas.width = INPUT_SIZE;
preCanvas.height = INPUT_SIZE;
const preCtx = preCanvas.getContext("2d", { willReadFrequently: true });

function preprocess() {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const scale = Math.min(INPUT_SIZE / vw, INPUT_SIZE / vh);
  const nw = Math.round(vw * scale);
  const nh = Math.round(vh * scale);
  const dx = Math.floor((INPUT_SIZE - nw) / 2);
  const dy = Math.floor((INPUT_SIZE - nh) / 2);

  preCtx.fillStyle = "#727272";
  preCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  preCtx.drawImage(video, 0, 0, vw, vh, dx, dy, nw, nh);

  const { data } = preCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const area = INPUT_SIZE * INPUT_SIZE;
  const input = new Float32Array(area * 3);
  for (let i = 0; i < area; i++) {
    input[i] = data[i * 4] / 255;               // R
    input[i + area] = data[i * 4 + 1] / 255;     // G
    input[i + area * 2] = data[i * 4 + 2] / 255; // B
  }
  return { input, scale, dx, dy };
}

function iou(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union <= 0 ? 0 : inter / union;
}

function nms(boxes) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const box of boxes) {
    let drop = false;
    for (const k of keep) {
      if (k.cls === box.cls && iou(box, k) > IOU_THRESHOLD) { drop = true; break; }
    }
    if (!drop) keep.push(box);
  }
  return keep;
}

// Парсинг выхода YOLOv8: [1, 84, 8400] -> боксы в координатах исходного кадра.
function postprocess(output, scale, dx, dy) {
  const data = output.data;
  const dims = output.dims; // [1, 84, 8400]
  const numClasses = dims[1] - 4;
  const numBoxes = dims[2];
  const boxes = [];

  for (let i = 0; i < numBoxes; i++) {
    let bestCls = -1;
    let bestScore = 0;
    for (let c = 0; c < numClasses; c++) {
      const s = data[(4 + c) * numBoxes + i];
      if (s > bestScore) { bestScore = s; bestCls = c; }
    }
    if (bestScore < CONF_THRESHOLD) continue;

    const cx = data[0 * numBoxes + i];
    const cy = data[1 * numBoxes + i];
    const w = data[2 * numBoxes + i];
    const h = data[3 * numBoxes + i];

    // из 640-letterbox обратно в координаты кадра
    const x = (cx - w / 2 - dx) / scale;
    const y = (cy - h / 2 - dy) / scale;
    boxes.push({ x, y, w: w / scale, h: h / scale, score: bestScore, cls: bestCls });
  }
  return nms(boxes);
}

function draw(boxes) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const lineW = Math.max(2, overlay.width / 320);
  ctx.lineWidth = lineW;
  ctx.font = `${Math.max(14, overlay.width / 40)}px -apple-system, system-ui, sans-serif`;
  ctx.textBaseline = "top";

  for (const b of boxes) {
    const color = COLORS[b.cls] || "#2ee6a6";
    ctx.strokeStyle = color;
    ctx.strokeRect(b.x, b.y, b.w, b.h);

    const label = `${COCO_CLASSES[b.cls]} ${Math.round(b.score * 100)}%`;
    const tw = ctx.measureText(label).width;
    const th = parseInt(ctx.font, 10) + 6;
    const ly = Math.max(0, b.y - th);
    ctx.fillStyle = color;
    ctx.fillRect(b.x - lineW / 2, ly, tw + 10, th);
    ctx.fillStyle = "#04130d";
    ctx.fillText(label, b.x + 5 - lineW / 2, ly + 3);
  }
}

async function loop() {
  if (!running) return;

  if (!inferring && session && video.readyState >= 2) {
    inferring = true;
    try {
      if (overlay.width !== video.videoWidth) resizeOverlay();
      const { input, scale, dx, dy } = preprocess();
      const tensor = new ort.Tensor("float32", input, [1, 3, INPUT_SIZE, INPUT_SIZE]);
      const feeds = {};
      feeds[session.inputNames[0]] = tensor;
      const results = await session.run(feeds);
      const output = results[session.outputNames[0]];
      const boxes = postprocess(output, scale, dx, dy);
      draw(boxes);

      const now = performance.now();
      const fps = 1000 / (now - lastTime);
      lastTime = now;
      fpsSmooth = fpsSmooth ? fpsSmooth * 0.85 + fps * 0.15 : fps;
      fpsEl.textContent = `${fpsSmooth.toFixed(0)} FPS`;
    } catch (e) {
      console.error(e);
    }
    inferring = false;
  }
  requestAnimationFrame(loop);
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    await loadModel();
    await startCamera();
    setStatus("");
    startScreen.classList.add("hidden");
    running = true;
    lastTime = performance.now();
    requestAnimationFrame(loop);
  } catch (e) {
    console.error(e);
    setStatus("Ошибка: " + (e.message || e));
    startBtn.disabled = false;
  }
});

// Регистрация service worker (офлайн + установка на домашний экран)
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  });
}
