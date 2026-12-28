"""Mark the lanes in a video file.

    python src/inference/video_infer.py drive.mp4 outputs/annotated_video.mp4 --every 2
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference.engine import UNetDetector, process_video  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    parser = argparse.ArgumentParser(description="Mark the lanes in a video file.")
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "outputs" / "annotated_video.mp4")
    parser.add_argument("--every", type=int, default=2, help="run the network on 1 in N frames (default 2)")
    args = parser.parse_args()

    detector = UNetDetector(str(ROOT / "models" / "best_model_v2_safe.pth"))

    def progress(done, total):
        if done % 30 == 0:
            print(f"Frame {done} of {total or '?'}")

    video, rows, _ = process_video(args.video.read_bytes(), args.video.suffix.lower(), detector, max(args.every, 1), progress)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(video)
    table = args.output.with_suffix(".csv")
    with open(table, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["time_s", "lanes", "offset_pct"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.output} and {table}")


if __name__ == "__main__":
    main()
