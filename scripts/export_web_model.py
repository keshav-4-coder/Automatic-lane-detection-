"""Convert the trained checkpoint to the small ONNX file used by the browser demo in docs/.

    pip install onnx onnxruntime
    python scripts/export_web_model.py

Weights are stored as 8-bit integers with one scale per output channel and turned back
into floats when the model loads. The file is about a quarter of the size, and the
calculations stay in floating point. The script checks the result on the sample photos.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import helper, numpy_helper
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from inference.engine import MODEL_SIZE  # noqa: E402
from inference.predict import load_model  # noqa: E402

CHECKPOINT = ROOT / "models" / "best_model_v2_safe.pth"
TARGET = ROOT / "docs" / "model" / "lane.onnx"


def shrink(model):
    """Replace each large convolution weight with int8 values plus a DequantizeLinear node."""
    graph = model.graph
    conv_weights = {node.input[1] for node in graph.node if node.op_type == "Conv"}
    kept, added = [], []
    for tensor in graph.initializer:
        values = numpy_helper.to_array(tensor)
        if tensor.name not in conv_weights or values.size < 512:
            kept.append(tensor)
            continue
        scale = np.abs(values).reshape(len(values), -1).max(axis=1) / 127
        scale = np.where(scale == 0, 1, scale).astype(np.float32)
        whole = np.clip(np.round(values / scale.reshape(-1, *[1] * (values.ndim - 1))), -127, 127).astype(np.int8)
        name = tensor.name
        kept += [numpy_helper.from_array(whole, name + "_int8"), numpy_helper.from_array(scale, name + "_scale"),
                 numpy_helper.from_array(np.zeros(len(values), np.int8), name + "_zero")]
        added.append(helper.make_node("DequantizeLinear", [name + "_int8", name + "_scale", name + "_zero"], [name], axis=0))
    nodes = added + list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(kept)
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model


def main():
    network = load_model(str(CHECKPOINT))
    width, height = MODEL_SIZE
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(network, torch.rand(1, 3, height, width), str(TARGET), input_names=["image"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    onnx.save(shrink(onnx.load(TARGET)), TARGET)

    session = onnxruntime.InferenceSession(str(TARGET))
    for path in sorted((ROOT / "data" / "sample_test_images").glob("*.jpg")):
        photo = np.asarray(Image.open(path).convert("RGB").resize(MODEL_SIZE), np.float32) / 255
        batch = photo.transpose(2, 0, 1)[None]
        with torch.no_grad():
            before = network(torch.from_numpy(batch)).numpy() > 0
        after = session.run(None, {"image": batch})[0] > 0
        print(f"{path.name}: masks agree with IoU {(before & after).sum() / max((before | after).sum(), 1):.3f}")
    print(f"Saved {TARGET.relative_to(ROOT)} ({TARGET.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
