import os
import torch
import numpy as np
import cv2
from PIL import Image


def compute_iou_dice(pred_mask, gt_mask, threshold=0.5):
    pred_bin = (pred_mask > threshold).astype(np.float32)
    gt_bin = (gt_mask > 0).astype(np.float32)

    intersection = (pred_bin * gt_bin).sum()
    union = pred_bin.sum() + gt_bin.sum() - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)

    dice = (2 * intersection + 1e-6) / (pred_bin.sum() + gt_bin.sum() + 1e-6)

    return iou, dice


def evaluate_on_test_set(model, entries, test_clips_dir, device, image_size=(256, 512)):
    model.eval()
    total_iou, total_dice, count = 0.0, 0.0, 0

    for entry in entries:
        img_path = os.path.join(test_clips_dir, entry['raw_file'])
        gt_mask_path = entry['mask_path']

        if not os.path.exists(img_path):
            continue

        image = Image.open(img_path).convert('RGB').resize(image_size)
        img_array = np.array(image, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(np.transpose(img_array, (2, 0, 1))).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor)
            pred_prob = torch.sigmoid(output).squeeze().cpu().numpy()

        gt_mask = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
        gt_mask_resized = cv2.resize(gt_mask, image_size)

        iou, dice = compute_iou_dice(pred_prob, gt_mask_resized)
        total_iou += iou
        total_dice += dice
        count += 1

        if count % 200 == 0:
            print(f"Processed {count} test images...")

    if count == 0:
        raise SystemExit("None of the test photos were found. Check the clips folder.")
    print("\n=== Final Test Set Results ===")
    print(f"Total images evaluated: {count}")
    print(f"Mean IoU: {total_iou/count:.4f}")
    print(f"Mean Dice: {total_dice/count:.4f}")

    return total_iou / count, total_dice / count


def main():
    import argparse
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(root / "src"))
    from evaluation.generate_gt_masks import generate_all_masks
    from inference.predict import load_model

    parser = argparse.ArgumentParser(description="Score the model on the TuSimple test split.")
    parser.add_argument("labels", help="test_label.json")
    parser.add_argument("clips", help="folder that the raw_file paths in the labels start from")
    parser.add_argument("--masks", default=str(root / "outputs" / "gt_masks"), help="where to write the true masks")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(str(root / "models" / "best_model_v2_safe.pth"), device=device)
    evaluate_on_test_set(model, generate_all_masks(args.labels, args.masks), args.clips, device)


if __name__ == "__main__":
    main()
