// Runs the model away from the page, so buttons keep working while it thinks.
import * as ort from "./vendor/ort.mjs";
import { toModelInput } from "./lane.js";

const WIDTH = 256, HEIGHT = 512;
const SIZES = { "model/lane.onnx": 6_819_194, "vendor/ort.wasm.gz": 3_799_585 };
const got = {};

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Part of the demo did not download (${response.status}).`);
  const parts = [];
  got[url] = 0;
  for (const reader = response.body.getReader(); ;) {
    const { value, done } = await reader.read();
    if (done) break;
    parts.push(value);
    got[url] += value.length;
    const sum = (o) => Object.values(o).reduce((a, b) => a + b, 0);
    postMessage({ type: "progress", share: Math.min(sum(got) / sum(SIZES), 1) });
  }
  return new Blob(parts);
}

/** Some servers unpack .gz files on the way, so look at the first bytes before unpacking. */
async function unpack(blob) {
  const [a, b] = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  const packed = a === 0x1f && b === 0x8b;
  return new Response(packed ? blob.stream().pipeThrough(new DecompressionStream("gzip")) : blob).arrayBuffer();
}

const ready = (async () => {
  const [model, runtime] = await Promise.all(Object.keys(SIZES).map(download));
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = await unpack(runtime);
  const session = await ort.InferenceSession.create(new Uint8Array(await model.arrayBuffer()));
  postMessage({ type: "ready" });
  return session;
})();
ready.catch((error) => postMessage({ type: "failed", message: error.message }));

onmessage = async ({ data }) => {
  try {
    const session = await ready;
    const started = performance.now();
    const input = toModelInput(data.pixels, data.width, data.height, WIDTH, HEIGHT);
    const { logits } = await session.run({ image: new ort.Tensor("float32", input, [1, 3, HEIGHT, WIDTH]) });
    const mask = Uint8Array.from(logits.data, (v) => (v > 0 ? 1 : 0)); // above 0 is a probability above 0.5
    postMessage({ type: "mask", id: data.id, mask, ms: performance.now() - started }, [mask.buffer]);
  } catch (error) {
    postMessage({ type: "failed", message: error.message });
  }
};
