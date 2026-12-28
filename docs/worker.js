// Runs the model away from the page, so buttons keep working while it thinks.
import { toModelInput } from "./lane.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const WIDTH = 256, HEIGHT = 512;
let session;

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`The model file did not download (${response.status}).`);
  const total = Number(response.headers.get("content-length")) || 6_819_194;
  const parts = [];
  let done = 0;
  for (const reader = response.body.getReader(); ;) {
    const { value, done: finished } = await reader.read();
    if (finished) break;
    parts.push(value);
    done += value.length;
    postMessage({ type: "progress", share: Math.min(done / total, 1) });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

const ready = (async () => {
  const [ort, model] = await Promise.all([import(ORT + "ort.wasm.min.mjs"), download("model/lane.onnx")]);
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 1, 4) : 1;
  session = await ort.InferenceSession.create(model);
  postMessage({ type: "ready" });
  return ort;
})();
ready.catch((error) => postMessage({ type: "failed", message: error.message }));

onmessage = async ({ data }) => {
  try {
    const ort = await ready;
    const started = performance.now();
    const input = toModelInput(data.pixels, data.width, data.height, WIDTH, HEIGHT);
    const { logits } = await session.run({ image: new ort.Tensor("float32", input, [1, 3, HEIGHT, WIDTH]) });
    const mask = Uint8Array.from(logits.data, (v) => (v > 0 ? 1 : 0)); // above 0 is a probability above 0.5
    postMessage({ type: "mask", id: data.id, mask, ms: performance.now() - started }, [mask.buffer]);
  } catch (error) {
    postMessage({ type: "failed", message: error.message });
  }
};
