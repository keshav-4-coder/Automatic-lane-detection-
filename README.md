# Autonomous Lane Detection

Finds the lane lines in road photos and dashcam video, and shows where the car sits in its lane.

**[Try the live demo](https://keshav-4-coder.github.io/Automatic-lane-detection-/)**: the trained network runs in your browser, on your own photo. Nothing is uploaded.

![Lane lines drawn on four highway photos](outputs/lanes.jpg)

## What it does

- Marks lane lines in a photo or video, at the original resolution
- Measures how far the car is from the middle of its lane
- Dashboard with a photo page, a video page and the training history
- Falls back to classic OpenCV line detection if the trained model cannot load
- Exports the marked video, and the position over time as CSV

## How it works

1. **Segment.** A U-Net with a MobileNetV2 encoder (6.6 million parameters) marks each pixel as lane paint or not.
2. **Trace.** Each line is followed upwards, row by row. Lines that meet near the horizon stay separate.
3. **Fit.** A second-degree curve is fitted to each line.
4. **Measure.** The two lines nearest the camera give the car's position.

## Run it

You need Python 3.10 or newer. Video playback in the dashboard also needs `ffmpeg`.

```bash
git clone https://github.com/keshav-4-coder/Automatic-lane-detection-.git
cd Automatic-lane-detection-
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

From the command line:

```bash
python src/inference/predict.py road.jpg                 # one photo, or none for the samples
python src/inference/video_infer.py drive.mp4 out.mp4    # a video, plus out.csv
python -m pytest                                         # tests (pip install pytest)
```

The live demo is the `docs/` folder. To try it locally: `python -m http.server -d docs`, then open http://localhost:8000

## Results

| Stage | IoU | Notes |
|---|---|---|
| Baseline, 20 epochs | 0.670 (best validation) | No augmentation, learning rate 0.001 |
| Continued, 15 more epochs | 0.763 (best validation) | Flips and brightness changes, learning rate 0.0003 |
| TuSimple test split | 0.519 (test) | True masks redrawn from lane coordinates as 10 px lines |

The test score cannot be compared directly with the validation scores, because the masks were drawn differently. These scores measure the network's mask. The tracing step has no score of its own; it was checked by eye on the sample photos and by tests on drawn roads.

The browser demo uses a smaller copy of the network (6.8 MB instead of 26 MB). On the five sample photos its masks match the original with an IoU of 0.98 or higher. `scripts/export_web_model.py` makes the copy and prints this check.

Training was tracked with MLflow: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Files

```
src/app.py          dashboard (Streamlit)
src/inference/      model loading, line tracing, photo and video tools
src/training/       loss, metric and training loop
src/evaluation/     test-set scoring
docs/               live demo: a static page using ONNX Runtime Web
models/             trained network
tests/              tests, run on GitHub for every push
```

## Limits

- Trained on US highways in good light. Expect mistakes at night, in rain, on unpainted roads and in city traffic.
- Position is a percentage of the image width, not metres. Metres would need camera calibration.
- `src/training/train.py` needs a dataset loader (`src/data/dataset.py`) that is not in this repository, so the training code is here for reading only.
- A study project, not a driving aid.

## Credit

The network, its training and evaluation, and the first version of the inference scripts are by [Jibachh Yadav](https://github.com/jibachyadav), from [autonomous-lane-detection](https://github.com/jibachyadav/autonomous-lane-detection).

[Keshav Thapa](https://github.com/keshav-4-coder) added the dashboard, video export, OpenCV fallback, safe model loading, row-by-row tracing, tests and the browser demo.

Training data: [TuSimple](https://github.com/TuSimple/tusimple-benchmark). Browser font: Overpass, under the SIL Open Font License.
