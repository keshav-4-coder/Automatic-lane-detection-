import hashlib
import io
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference.engine import ClassicDetector, UNetDetector, process_video  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "models" / "best_model_v2_safe.pth"
SAMPLES = ROOT / "data" / "sample_test_images"
MLFLOW_DB = ROOT / "mlflow.db"
SCREENSHOTS = ROOT / "outputs" / "screenshots"

CENTRED_PCT = 3    # within this % of image width counts as centred
GAUGE_PCT = 20     # the gauge's edge

st.set_page_config(page_title="Lane Detection", page_icon="🛣️", layout="wide")


@st.cache_resource(show_spinner="Loading the lane model...")
def load_unet(path, modified):  # `modified` reloads the model when the file is replaced
    return UNetDetector(path)


def choose_detector():
    """Sidebar control. Falls back to OpenCV, and says why, if the model cannot load."""
    try:
        modified = CHECKPOINT.stat().st_mtime if CHECKPOINT.exists() else 0
        unet, problem = load_unet(str(CHECKPOINT), modified), None
    except Exception as error:
        unet, problem = None, str(error).replace(f"{ROOT}{os.sep}", "")

    with st.sidebar:
        st.subheader("Detection method")
        options = ([UNetDetector.name] if unet else []) + [ClassicDetector.name]
        picked = st.radio("Detection method", options, label_visibility="collapsed")
        if unet:
            st.caption(f"Model loaded on {'GPU' if unet.device == 'cuda' else 'CPU'}.")
        if picked == ClassicDetector.name:
            st.caption("Finds straight lines from edges, without the trained model. Less reliable on curves and in shadow.")
    if problem:
        st.warning(f"**The trained model did not load, so results use OpenCV lines instead.**\n\n{problem}")
    return unet if picked == UNetDetector.name else ClassicDetector()


def describe(offset):
    if offset is None:
        return "Position unknown", "Two lane lines are needed to measure position."
    if abs(offset) <= CENTRED_PCT:
        return "Centred in lane", f"{abs(offset):.1f}% of image width from the lane centre"
    side = "right" if offset > 0 else "left"
    return f"{side.capitalize()} of centre", f"{abs(offset):.1f}% of image width {side} of the lane centre"


def lane_gauge(offset):
    """A view down the lane, with the car placed where the camera sits in it."""
    title, detail = describe(offset)
    car = ""
    if offset is not None:
        x = 300 + max(-1, min(1, offset / GAUGE_PCT)) * 150
        car = (f'<g transform="translate({x:.0f} 96)">'
               '<rect x="-31" y="26" width="12" height="13" fill="#0F1417"/>'
               '<rect x="19" y="26" width="12" height="13" fill="#0F1417"/>'
               '<path d="M-23 2 L-16 -17 H16 L23 2 Z" fill="#B9CBD6"/>'
               '<rect x="-34" y="0" width="68" height="29" rx="5" fill="#F5F7F8"/>'
               '<rect x="-30" y="8" width="13" height="7" fill="#C8322B"/>'
               '<rect x="17" y="8" width="13" height="7" fill="#C8322B"/></g>')
    st.image(f"""<svg xmlns="http://www.w3.org/2000/svg" width="600" height="150" viewBox="0 0 600 150">
      <rect width="600" height="150" fill="#333C42"/>
      <polygon points="215,0 385,0 520,150 80,150" fill="#3F4A51"/>
      <path d="M215 0 L80 150 M385 0 L520 150" stroke="#FFC400" stroke-width="9"/>
      <path d="M300 0 V150" stroke="#F5F7F8" stroke-width="2" stroke-dasharray="7 9" opacity=".55"/>
      {car}
    </svg>""", width="stretch")
    st.subheader(title, anchor=False)
    st.write(detail)


def image_page():
    st.title("Find the lane in a road photo", anchor=False)
    detector = choose_detector()
    st.session_state.setdefault("upload_round", 0)

    uploaded = st.file_uploader("Upload a road photo", type=["jpg", "jpeg", "png"],
                                key=f"image_{st.session_state.upload_round}")
    samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if uploaded:
        source, name = uploaded, Path(uploaded.name).stem
    else:
        if not samples:
            st.info("Upload a photo taken from inside a car, facing the road.")
            return
        picked = st.segmented_control("Or use a sample", samples, default=samples[0],
                                      format_func=lambda p: p.stem.replace("_", " ").capitalize())
        source = picked or samples[0]
        name = source.stem

    try:
        photo = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file is not a readable image. Upload a JPG or PNG.")
        return
    photo.thumbnail((1920, 1920))
    with st.spinner("Finding lanes..."):
        result = detector.detect(np.array(photo))

    main, side = st.columns([3, 2], gap="large")
    with main:
        view = st.segmented_control("View", ["Lanes", "Original", "Mask"], default="Lanes",
                                    label_visibility="collapsed")
        shown = {"Original": photo, "Mask": (result.mask * 255).astype("uint8")}.get(view, result.image)
        st.image(shown, width="stretch")
    with side:
        lane_gauge(result.offset_pct)
        st.write(f"**{result.lanes}** lane {'line' if result.lanes == 1 else 'lines'} found")
        file = io.BytesIO()
        Image.fromarray(result.image).save(file, "PNG")
        st.download_button("Download image", file.getvalue(), f"{name}_lanes.png", "image/png")
        if uploaded and st.button("Clear photo"):
            st.session_state.upload_round += 1
            st.rerun()


def video_page():
    st.title("Track the lane through a video", anchor=False)
    detector = choose_detector()
    uploaded = st.file_uploader("Upload a dashcam video (under 15 seconds is quickest)", type=["mp4", "mov", "avi"])
    every = st.select_slider("Run detection on", [1, 2, 3, 5], value=2,
                             format_func=lambda n: "every frame" if n == 1 else f"1 in {n} frames")
    if not uploaded:
        return

    data = uploaded.getvalue()
    key = (hashlib.sha256(data).hexdigest(), detector.name, every)
    if st.button("Find lanes", type="primary"):
        bar = st.progress(0.0, "Starting...")

        def progress(done, total):
            if done % 5 == 0 or done == total:
                bar.progress(min(done / total, 1.0) if total > 0 else 0.0,
                             f"Frame {done} of {total}" if total > 0 else f"Frame {done}")
        try:
            output = process_video(data, Path(uploaded.name).suffix.lower(), detector, every, progress)
            st.session_state.video = (key, output)
        except ValueError as error:
            st.error(str(error))
        finally:
            bar.empty()

    saved = st.session_state.get("video")
    if not saved or saved[0] != key:
        return
    video, rows, playable = saved[1]
    table = pd.DataFrame(rows)
    table["offset_pct"] = pd.to_numeric(table["offset_pct"])
    known = table["offset_pct"].dropna()

    main, side = st.columns([3, 2], gap="large")
    with main:
        if playable:
            st.video(video)
        else:
            st.warning("ffmpeg is missing, so the video cannot play here. Install it with "
                       "`sudo apt install ffmpeg`, or download the video below.")
        st.download_button("Download video", video, f"{Path(uploaded.name).stem}_lanes.mp4", "video/mp4")
    with side:
        if known.empty:
            st.subheader("Position unknown", anchor=False)
            st.write("No frame showed two lane lines.")
        else:
            centred = (known.abs() <= CENTRED_PCT).mean() * 100
            a, b = st.columns(2)
            a.metric("Time centred", f"{centred:.0f}%", help=f"Of the frames with a known position, the share within {CENTRED_PCT}% of image width of the lane centre.")
            b.metric("Position known", f"{len(known) / len(table) * 100:.0f}%", help="Share of checked frames where two lane lines were found.")
            st.line_chart(table, x="time_s", y="offset_pct", x_label="Seconds",
                          y_label="Left (−) or right (+), % of width", color="#1D5C96", height=260)
        st.download_button("Download measurements", table.to_csv(index=False), "lane_offset.csv", "text/csv")


@st.cache_data
def read_runs(path, modified):
    with sqlite3.connect(f"{Path(path).as_uri()}?mode=ro", uri=True) as db:
        runs = pd.read_sql("SELECT run_uuid, name, status, start_time FROM runs "
                           "WHERE lifecycle_stage = 'active' ORDER BY start_time", db)
        metrics = pd.read_sql("SELECT run_uuid, key, value, step FROM metrics WHERE NOT is_nan ORDER BY step", db)
        params = pd.read_sql("SELECT run_uuid, key, value FROM params", db)
    runs["name"] = runs["name"].fillna(runs["run_uuid"].str[:8])
    repeated = runs["name"].duplicated(keep=False)
    runs.loc[repeated, "name"] += " (" + runs["run_uuid"].str[:4] + ")"
    names = runs[["run_uuid", "name"]].rename(columns={"name": "run"})
    return runs, metrics.merge(names), params.merge(names)


def training_page():
    st.title("How the model was trained", anchor=False)
    try:
        if not MLFLOW_DB.exists():
            raise FileNotFoundError("mlflow.db is not in the project folder")
        runs, metrics, params = read_runs(str(MLFLOW_DB), MLFLOW_DB.stat().st_mtime)
    except Exception as error:
        st.info(f"Training records could not be read: {error}.")
        runs = metrics = params = pd.DataFrame()

    if not metrics.empty:
        metric = st.selectbox("Metric", sorted(metrics["key"].unique()))
        chosen = metrics[metrics["key"] == metric]
        history = chosen.pivot_table(index="step", columns="run", values="value", aggfunc="last")
        if len(history) > 1:
            st.line_chart(history, x_label="Step", y_label=metric)
        st.subheader("Final value of each metric", anchor=False)
        final = metrics.groupby(["run", "key"])["value"].last().unstack("key")
        st.dataframe(final, width="stretch")
    elif len(runs):
        st.info("The MLflow runs have no metrics.")
    if not params.empty:
        st.subheader("Settings used", anchor=False)
        st.dataframe(params.pivot_table(index="key", columns="run", values="value", aggfunc="last"), width="stretch")

    shots = sorted(SCREENSHOTS.glob("*.png"))
    if shots:
        with st.expander("MLflow screenshots"):
            for shot in shots:
                st.image(str(shot), caption=shot.stem.replace("_", " "), width="stretch")


st.navigation([
    st.Page(image_page, title="Photo", icon=":material/image:", default=True),
    st.Page(video_page, title="Video", icon=":material/movie:"),
    st.Page(training_page, title="Training", icon=":material/monitoring:"),
], position="top").run()
