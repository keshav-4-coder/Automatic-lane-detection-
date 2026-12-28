"""Load the trained U-Net, find lanes in photos, and save the pictures.

    python src/inference/predict.py            # every photo in data/sample_test_images
    python src/inference/predict.py road.jpg   # your own photos
"""
import os
import sys
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference.checkpoint import usable_checkpoint  # noqa: E402
from inference.postprocess import compute_lane_offset, draw_lanes, find_lanes  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent


def load_model(checkpoint_path, device="cpu"):
    model = smp.Unet(encoder_name="mobilenet_v2", encoder_weights=None, in_channels=3, classes=1)
    path = usable_checkpoint(checkpoint_path)  # older checkpoint files are converted safely first
    try:
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    finally:
        if path != checkpoint_path:
            os.unlink(path)
    return model.to(device).eval()


def preprocess_image(image_path, image_size=(256, 512)):
    image = Image.open(image_path).convert("RGB").resize(image_size)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return image, torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)


def predict_mask(model, img_tensor, threshold=0.5):
    with torch.no_grad():
        prob = torch.sigmoid(model(img_tensor))
    return (prob > threshold).float().squeeze().cpu().numpy()


def save_figure(image, mask, save_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    height, width = mask.shape
    lanes = find_lanes(mask)
    drawn = draw_lanes(image, lanes, (width, height))
    offset = compute_lane_offset(lanes, width, height)
    offset_text = f"offset {offset:.1f} px" if offset is not None else "offset unknown"

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, picture, title in zip(axes, (image, mask, drawn), ("Photo", "Predicted mask", f"Fitted lanes ({offset_text})")):
        axis.imshow(picture, cmap="gray" if picture is mask else None)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(save_path)
    plt.close(figure)
    return offset_text


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(str(ROOT / "models" / "best_model_v2_safe.pth"), device=device)
    photos = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "data" / "sample_test_images").glob("*.jpg"))
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    for photo in photos:
        image, tensor = preprocess_image(photo)
        mask = predict_mask(model, tensor.to(device))
        target = output / f"lanes_{photo.stem}.png"
        print(f"{target.relative_to(ROOT)}: {save_figure(image, mask, target)}")


if __name__ == "__main__":
    main()
