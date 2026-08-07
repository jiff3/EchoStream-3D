"""Polished local Streamlit research dashboard for EchoStream-3D."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from echostream.app.dashboard import (
    MOCK_MODE_LABEL,
    RESEARCH_DISCLAIMER,
    DashboardModels,
    DashboardSession,
    DashboardValidationError,
    build_dashboard_exports,
    build_dashboard_frames,
    discover_processed_cases,
    frame_results_table,
    is_synthetic_demo_case,
    load_case_affine,
    load_dashboard_models,
    prepare_mask_mesh,
    validate_dashboard_paths,
)
from echostream.config import EchoStreamConfig, load_config
from echostream.data.dataset import load_processed_case
from echostream.models.inference import find_latest_checkpoint
from echostream.quality.corruptions import CORRUPTION_PROFILES
from echostream.types import StreamAction, StreamFrameResult


def configuration_path() -> Path:
    """Read an optional `--config` argument while tolerating Streamlit flags."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    arguments, _ = parser.parse_known_args()
    return Path(arguments.config)


@st.cache_resource(show_spinner=False)
def cached_config(path: str) -> EchoStreamConfig:
    """Load and cache one validated application configuration."""
    return load_config(path)


@st.cache_resource(show_spinner="Loading model checkpoints…")
def cached_dashboard_models(
    config_path: str,
    segmentation_checkpoint: str,
    refinement_checkpoint: str,
    device_choice: str,
    threshold: float,
    mock_mode: bool,
) -> DashboardModels:
    """Load model predictors once per checkpoint/device/threshold combination."""
    config = cached_config(config_path)
    return load_dashboard_models(
        config,
        segmentation_checkpoint or None,
        refinement_checkpoint or None,
        device_choice=device_choice,
        threshold=threshold,
        mock_mode=mock_mode,
    )


@st.cache_data(show_spinner=False)
def cached_case_information(path: str) -> tuple[tuple[int, int, int], bool]:
    """Cache a processed volume's shape and synthetic-demonstration label."""
    image, _ = load_processed_case(path, mmap=True)
    return (
        (int(image.shape[0]), int(image.shape[1]), int(image.shape[2])),
        is_synthetic_demo_case(path),
    )


def _default_checkpoint(config: EchoStreamConfig, model_types: set[str]) -> str:
    checkpoint = find_latest_checkpoint(config, model_types)
    return "" if checkpoint is None else str(checkpoint)


def _display_rgb(image: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    return np.repeat(values[..., None], 3, axis=2)


def _segmentation_overlay(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    base = _display_rgb(image)
    if mask is None:
        return base
    selected = np.asarray(mask, dtype=bool)
    overlay = base.copy()
    overlay[selected] = 0.35 * overlay[selected] + 0.65 * np.asarray(
        [0.05, 0.85, 0.40], dtype=np.float32
    )
    rendered: np.ndarray = np.clip(overlay, 0.0, 1.0)
    return rendered


def _error_overlay(
    image: np.ndarray,
    prediction: np.ndarray | None,
    ground_truth: np.ndarray | None,
) -> np.ndarray:
    base = _display_rgb(image)
    if prediction is None or ground_truth is None:
        return base
    predicted = np.asarray(prediction, dtype=bool)
    expected = np.asarray(ground_truth, dtype=bool)
    false_positive = predicted & ~expected
    false_negative = ~predicted & expected
    true_positive = predicted & expected
    base[true_positive] = 0.35 * base[true_positive] + 0.65 * np.asarray([0.10, 0.85, 0.35])
    base[false_positive] = 0.25 * base[false_positive] + 0.75 * np.asarray([1.00, 0.25, 0.15])
    base[false_negative] = 0.25 * base[false_negative] + 0.75 * np.asarray([0.15, 0.45, 1.00])
    rendered: np.ndarray = np.clip(base, 0.0, 1.0)
    return rendered


def _heatmap(values: np.ndarray, title: str, colorscale: str = "Viridis") -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=np.asarray(values, dtype=np.float32),
            zmin=0.0,
            zmax=1.0,
            colorscale=colorscale,
            colorbar={"thickness": 10},
            hovertemplate="x=%{x}<br>y=%{y}<br>value=%{z:.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=title,
        height=330,
        margin={"l": 8, "r": 8, "t": 38, "b": 8},
        xaxis={"visible": False, "scaleanchor": "y"},
        yaxis={"visible": False, "autorange": "reversed"},
    )
    return figure


def _render_image_panels(result: StreamFrameResult | None, fallback_image: np.ndarray) -> None:
    image = (
        fallback_image
        if result is None
        else result.frame.observed_center_slice
        if result.frame.observed_center_slice is not None
        else result.frame.image
    )
    ground_truth = None if result is None else result.frame.ground_truth
    probability = None if result is None else result.probability
    mask = None if result is None else result.mask
    entropy = (
        None
        if result is None
        or result.uncertainty is None
        or result.uncertainty.pixelwise_entropy is None
        else result.uncertainty.pixelwise_entropy
    )
    propagated = (
        None if result is None or result.propagation is None else result.propagation.probability
    )

    columns = st.columns(4)
    columns[0].image(image, caption="Observed ultrasound", clamp=True, width="stretch")
    columns[1].image(
        _segmentation_overlay(image, mask),
        caption="Segmentation overlay" if mask is not None else "Segmentation unavailable",
        clamp=True,
        width="stretch",
    )
    if probability is None:
        columns[2].info("No valid probability for this frame.")
    else:
        columns[2].plotly_chart(
            _heatmap(probability, "Prediction probability"),
            width="stretch",
            key="probability_heatmap",
        )
    if entropy is None:
        columns[3].info("Entropy is unavailable until a prediction is made.")
    else:
        columns[3].plotly_chart(
            _heatmap(entropy, "Pixelwise entropy", "Magma"),
            width="stretch",
            key="entropy_heatmap",
        )

    second = st.columns(3)
    if propagated is None:
        second[0].info("No propagated prior is available for this frame.")
    else:
        second[0].plotly_chart(
            _heatmap(propagated, "Propagated previous probability"),
            width="stretch",
            key="propagated_heatmap",
        )
    if ground_truth is None:
        second[1].info("Ground truth is not available for this case.")
    else:
        second[1].image(
            ground_truth.astype(np.uint8) * 255,
            caption="Ground truth (evaluation only)",
            clamp=True,
            width="stretch",
        )
    second[2].image(
        _error_overlay(image, mask, ground_truth),
        caption="Error overlay — green TP, red FP, blue FN",
        clamp=True,
        width="stretch",
    )


def _format_optional(value: float | None, suffix: str = "", digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def _render_frame_status(result: StreamFrameResult | None) -> None:
    st.subheader("Current-frame status")
    if result is None:
        st.info("The session is reset. Select Next frame or Auto-play to begin inference.")
        return
    action = result.decision.action
    if action is StreamAction.ABSTAIN:
        st.error("Prediction unreliable — reacquisition or manual review recommended.")
    st.markdown(
        f"<div class='action-pill action-{action.value}'>"
        f"{action.value.upper()} · {result.decision.reason_code}</div>",
        unsafe_allow_html=True,
    )
    st.caption(result.decision.explanation or result.decision.reason)
    registration_error = (
        None if result.propagation is None else result.propagation.registration_error
    )
    entropy = None if result.uncertainty is None else result.uncertainty.mean_entropy
    first = st.columns(5)
    first[0].metric("Slice", result.frame.index)
    first[1].metric("Quality", f"{result.quality.score:.3f}")
    first[2].metric("Image change", f"{result.decision.change_score:.3f}")
    first[3].metric("Entropy", _format_optional(entropy))
    first[4].metric("Registration error", _format_optional(registration_error))
    second = st.columns(4)
    second[0].metric("Frame latency", f"{result.latency_ms:.2f} ms")
    second[1].metric("Current Dice", _format_optional(result.dice))
    second[2].metric("Prediction valid", "YES" if result.prediction_valid else "NO")
    second[3].metric(
        "Corruptions",
        "none"
        if not result.frame.applied_corruptions
        else str(len(result.frame.applied_corruptions)),
    )
    st.caption(
        "Applied corruptions: "
        + (
            "none"
            if not result.frame.applied_corruptions
            else ", ".join(result.frame.applied_corruptions)
        )
    )


def _line_chart(
    table: pd.DataFrame,
    y: str | list[str],
    title: str,
    y_label: str,
    key: str,
) -> None:
    figure = px.line(table, x="slice_index", y=y, markers=True, title=title)
    figure.update_layout(
        height=300,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        xaxis_title="Slice index",
        yaxis_title=y_label,
        legend_title_text="",
    )
    st.plotly_chart(figure, width="stretch", key=key)


def _render_session_charts(session: DashboardSession) -> None:
    st.subheader("Live session traces")
    if not session.results:
        st.info("Charts will populate as frames are processed.")
        return
    table = frame_results_table(session.results)
    table["entropy"] = [
        np.nan if result.uncertainty is None else result.uncertainty.mean_entropy
        for result in session.results
    ]
    table["dice"] = [np.nan if result.dice is None else result.dice for result in session.results]
    table["cumulative_full_percent"] = (
        table["action"].eq(StreamAction.FULL.value).expanding().mean() * 100.0
    )
    table["cumulative_reuse_percent"] = (
        table["action"].eq(StreamAction.REUSE.value).expanding().mean() * 100.0
    )
    left, right = st.columns(2)
    with left:
        _line_chart(table, "total_latency_ms", "Total latency", "Milliseconds", "latency")
        _line_chart(table, "entropy", "Predictive entropy", "Normalized entropy", "entropy")
        _line_chart(
            table,
            "foreground_area_pixels",
            "Predicted foreground area",
            "Pixels",
            "foreground",
        )
    with right:
        _line_chart(table, "quality_score", "Input quality", "Quality score", "quality")
        _line_chart(table, "dice", "Per-frame Dice", "Dice", "dice")
        actions = px.scatter(
            table,
            x="slice_index",
            y="action",
            color="action",
            color_discrete_map={
                "full": "#3b82f6",
                "refine": "#f59e0b",
                "reuse": "#22c55e",
                "abstain": "#ef4444",
            },
            title="Controller action timeline",
        )
        actions.update_traces(marker={"size": 11})
        actions.update_layout(
            height=300,
            margin={"l": 10, "r": 10, "t": 45, "b": 10},
            showlegend=False,
        )
        st.plotly_chart(actions, width="stretch", key="action_timeline")
    _line_chart(
        table,
        ["cumulative_full_percent", "cumulative_reuse_percent"],
        "Cumulative inference allocation",
        "Percentage of processed frames",
        "cumulative_actions",
    )


def _render_reconstruction(session: DashboardSession, show_3d: bool) -> None:
    st.subheader("Reconstructed 3D output")
    _, mask, validity = session.reconstructed_volumes()
    valid_mask = np.logical_and(mask, validity)
    valid_slices = np.flatnonzero(np.any(validity, axis=(1, 2)))
    left, right = st.columns([1, 2])
    with left:
        st.metric("Valid processed slices", len(valid_slices))
        if np.any(valid_mask):
            st.image(
                np.max(valid_mask, axis=0).astype(np.uint8) * 255,
                caption="Valid-mask maximum projection",
                clamp=True,
                width="stretch",
            )
        else:
            st.info("The valid reconstructed mask is currently empty.")
    with right:
        if not show_3d:
            st.info("3D mesh rendering is hidden to conserve CPU and memory.")
            return
        mesh = prepare_mask_mesh(mask, validity, max_voxels=96**3, max_faces=30_000)
        if mesh is None:
            st.info("No valid foreground is available for a 3D surface.")
            return
        vertices, faces = mesh.vertices_xyz, mesh.faces
        figure = go.Figure(
            data=[
                go.Mesh3d(
                    x=vertices[:, 0],
                    y=vertices[:, 1],
                    z=vertices[:, 2],
                    i=faces[:, 0],
                    j=faces[:, 1],
                    k=faces[:, 2],
                    color="#22c55e",
                    opacity=0.65,
                    flatshading=True,
                )
            ]
        )
        figure.update_layout(
            height=450,
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            title=f"Bounded marching-cubes mesh · downsample x{mesh.downsample_factor}",
            scene={"aspectmode": "data"},
        )
        st.plotly_chart(figure, width="stretch", key="mask_mesh")


def _render_exports(session: DashboardSession, case_path: Path) -> None:
    st.subheader("Export research session")
    exports = build_dashboard_exports(session, affine=load_case_affine(case_path))
    stem = f"{session.frames[0].case_id}_echostream"
    columns = st.columns(3)
    columns[0].download_button(
        "Frame-level CSV",
        exports.frame_csv,
        file_name=f"{stem}_frames.csv",
        mime="text/csv",
        width="stretch",
    )
    columns[1].download_button(
        "Session-summary JSON",
        exports.summary_json,
        file_name=f"{stem}_summary.json",
        mime="application/json",
        width="stretch",
    )
    columns[2].download_button(
        "Research report",
        exports.report_markdown,
        file_name=f"{stem}_report.md",
        mime="text/markdown",
        width="stretch",
    )
    second = st.columns(3)
    second[0].download_button(
        "Predicted mask NIfTI",
        exports.predicted_mask_nifti_gz,
        file_name=f"{stem}_predicted_mask.nii.gz",
        mime="application/gzip",
        width="stretch",
    )
    second[1].download_button(
        "Validity mask NIfTI",
        exports.validity_mask_nifti_gz,
        file_name=f"{stem}_validity_mask.nii.gz",
        mime="application/gzip",
        width="stretch",
    )
    second[2].download_button(
        "Probability volume NPZ",
        exports.probability_npz,
        file_name=f"{stem}_probability.npz",
        mime="application/octet-stream",
        width="stretch",
    )


def _session_fingerprint(values: tuple[Any, ...]) -> str:
    return repr(values)


def _configure_sidebar(
    config: EchoStreamConfig,
    config_text: str,
) -> tuple[dict[str, Any], EchoStreamConfig] | None:
    sidebar = st.sidebar
    sidebar.header("Research controls")
    processed_default = str(config.paths.resolve(config.paths.processed_data))
    processed_directory = sidebar.text_input("Processed-data directory", processed_default)
    try:
        records = discover_processed_cases(processed_directory)
    except DashboardValidationError as error:
        sidebar.error(str(error))
        return None
    case_ids = [record.case_id for record in records]
    case_id = sidebar.selectbox(
        "Case selection",
        case_ids,
        index=min(config.application.default_case_index, len(case_ids) - 1),
    )
    record = next(item for item in records if item.case_id == case_id)
    try:
        shape, synthetic = cached_case_information(str(record.image_path))
    except (OSError, ValueError, KeyError) as error:
        sidebar.error(f"Could not load processed case {record.case_id}: {error}")
        return None
    default_segmentation = _default_checkpoint(config, {"unet25d"})
    default_refinement = _default_checkpoint(config, {"mask_refiner"})
    segmentation_checkpoint = sidebar.text_input(
        "Segmentation checkpoint",
        default_segmentation,
        help="Clear this field to expose the optional mock-mode control.",
    )
    refinement_checkpoint = sidebar.text_input(
        "Optional refinement checkpoint",
        default_refinement,
        help="Leave blank to disable refinement; requested refine actions fall back to full.",
    )
    mock_mode = sidebar.checkbox(
        "Enable deterministic mock mode",
        value=False,
        help="Interface testing only. Mock predictions are never presented as model results.",
    )
    if not segmentation_checkpoint.strip() and not mock_mode:
        sidebar.info(
            "A trained checkpoint is required for real inference. Enable the clearly labeled "
            "mock mode only to test interface behavior."
        )
    device_choice = sidebar.selectbox("Device", ("auto", "cpu", "cuda", "mps"))
    threshold = sidebar.slider(
        "Segmentation threshold", 0.05, 0.95, float(config.stream.threshold), 0.01
    )
    direction = sidebar.radio("Stream direction", ("forward", "reverse"), horizontal=True)
    corruption_profile = sidebar.selectbox("Corruption profile", tuple(CORRUPTION_PROFILES.keys()))
    corruption_severity = sidebar.slider(
        "Corruption severity",
        0.0,
        1.0,
        0.0 if corruption_profile == "none" else float(config.corruption.severity_min),
        0.05,
        disabled=corruption_profile == "none",
    )
    seed = int(sidebar.number_input("Random seed", min_value=0, value=config.seed, step=1))
    with sidebar.expander("Controller thresholds", expanded=False):
        abstain_quality = st.slider(
            "Abstain quality", 0.0, 1.0, float(config.controller.abstain_quality_threshold), 0.01
        )
        full_change = st.slider(
            "Full change", 0.0, 1.0, float(config.controller.full_change_threshold), 0.01
        )
        refine_change = st.slider(
            "Refine change",
            0.0,
            full_change,
            min(float(config.controller.refine_change_threshold), full_change),
            0.01,
        )
        full_entropy = st.slider(
            "Full entropy", 0.0, 1.0, float(config.controller.full_entropy_threshold), 0.01
        )
        refine_entropy = st.slider(
            "Refine entropy",
            0.0,
            full_entropy,
            min(float(config.controller.refine_entropy_threshold), full_entropy),
            0.01,
        )
        disagreement = st.slider(
            "Full temporal disagreement",
            0.0,
            1.0,
            float(config.controller.full_disagreement_threshold),
            0.01,
        )
        registration_error = st.slider(
            "Maximum registration error",
            0.0,
            1.0,
            float(config.controller.max_registration_error),
            0.01,
        )
        max_steps = int(
            st.number_input(
                "Maximum steps between full inferences",
                min_value=1,
                max_value=100,
                value=config.stream.max_steps_since_full,
            )
        )
    speed = sidebar.slider("Auto-play speed (frames/s)", 0.5, 10.0, 2.0, 0.5)
    start_slice, end_slice = sidebar.slider(
        "Start slice / end slice",
        min_value=0,
        max_value=shape[0] - 1,
        value=(0, shape[0] - 1),
    )
    show_3d = sidebar.checkbox("Show 3D reconstruction", value=False)
    runtime_controller = replace(
        config.controller,
        abstain_quality_threshold=abstain_quality,
        full_change_threshold=full_change,
        refine_change_threshold=refine_change,
        full_entropy_threshold=full_entropy,
        refine_entropy_threshold=refine_entropy,
        full_disagreement_threshold=disagreement,
        max_registration_error=registration_error,
    )
    runtime_config = replace(
        config,
        seed=seed,
        controller=runtime_controller,
        stream=replace(
            config.stream,
            threshold=threshold,
            max_steps_since_full=max_steps,
        ),
    )
    values: dict[str, Any] = {
        "config_text": config_text,
        "processed_directory": processed_directory,
        "record": record,
        "synthetic": synthetic,
        "shape": shape,
        "segmentation_checkpoint": segmentation_checkpoint.strip(),
        "refinement_checkpoint": refinement_checkpoint.strip(),
        "mock_mode": mock_mode,
        "device_choice": device_choice,
        "threshold": threshold,
        "direction": direction,
        "corruption_profile": corruption_profile,
        "corruption_severity": corruption_severity,
        "seed": seed,
        "start_slice": start_slice,
        "end_slice": end_slice,
        "speed": speed,
        "show_3d": show_3d,
    }
    return values, runtime_config


def _playback_controls(session: DashboardSession, speed: float) -> None:
    st.subheader("Playback")
    previous, next_frame, auto, pause, restart, remaining = st.columns(6)
    if previous.button("← Previous", width="stretch"):
        session.previous()
        st.rerun()
    if next_frame.button("Next →", width="stretch"):
        session.process_next()
        st.rerun()
    if auto.button("▶ Auto-play", width="stretch"):
        st.session_state["dashboard_autoplay"] = True
        session.view_position = len(session.results) - 1
        st.rerun()
    if pause.button("Ⅱ Pause", width="stretch"):
        st.session_state["dashboard_autoplay"] = False
        st.rerun()
    if restart.button("↻ Restart", width="stretch"):
        session.restart()
        session.process_next()
        st.session_state["dashboard_autoplay"] = False
        st.rerun()
    if remaining.button("Process remaining", width="stretch"):
        with st.spinner("Processing the finite remaining volume…"):
            session.process_remaining()
        st.session_state["dashboard_autoplay"] = False
        st.rerun()
    jump_columns = st.columns([3, 1])
    jump_slice = jump_columns[0].select_slider(
        "Jump to physical slice",
        options=[frame.index for frame in session.frames],
        value=(
            session.current_result.frame.index
            if session.current_result is not None
            else session.frames[0].index
        ),
    )
    if jump_columns[1].button("Jump", width="stretch"):
        session.jump_to_slice(int(jump_slice))
        st.rerun()
    st.caption(
        f"Processed {session.processed_count}/{len(session.frames)} frames · "
        f"auto-play {'running' if st.session_state.get('dashboard_autoplay', False) else 'paused'} "
        f"at {speed:.1f} frames/s"
    )


def run_application() -> None:
    """Render the complete local research dashboard and finite playback loop."""
    st.set_page_config(
        page_title="EchoStream-3D Research",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 3rem;}
        [data-testid="stMetric"] {background: rgba(46, 160, 100, 0.07); border: 1px solid rgba(120,120,120,.18); padding: .7rem; border-radius: .7rem;}
        .action-pill {display:inline-block; color:white; font-weight:700; letter-spacing:.04em; padding:.42rem .8rem; border-radius:999px; margin:.2rem 0 .4rem 0;}
        .action-full {background:#2563eb;} .action-refine {background:#d97706;}
        .action-reuse {background:#16a34a;} .action-abstain {background:#dc2626;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("EchoStream-3D")
    st.caption("Quality-aware incremental volumetric-ultrasound research dashboard")
    config_text = st.sidebar.text_input("Configuration file", str(configuration_path().resolve()))
    try:
        config = cached_config(str(Path(config_text).expanduser().resolve()))
    except (FileNotFoundError, OSError, ValueError, TypeError) as error:
        st.sidebar.error(f"Could not load configuration: {error}")
        st.error("Correct the configuration path in the sidebar to continue.")
        return
    configured = _configure_sidebar(config, config_text)
    if configured is None:
        st.error("Correct the processed-data path in the sidebar to continue.")
        return
    values, runtime_config = configured
    errors = validate_dashboard_paths(
        config_text,
        values["processed_directory"],
        values["segmentation_checkpoint"],
        values["refinement_checkpoint"],
        mock_mode=bool(values["mock_mode"]),
    )
    if errors:
        for validation_message in errors:
            st.sidebar.error(validation_message)
        st.error("Resolve the sidebar validation errors before starting a session.")
        return
    try:
        models = cached_dashboard_models(
            str(Path(config_text).expanduser().resolve()),
            str(values["segmentation_checkpoint"]),
            str(values["refinement_checkpoint"]),
            str(values["device_choice"]),
            float(values["threshold"]),
            bool(values["mock_mode"]),
        )
    except DashboardValidationError as error:
        st.sidebar.error(str(error))
        st.error("Model loading failed. No predictions were produced.")
        return
    record = values["record"]
    fingerprint = _session_fingerprint(
        (
            record.image_path,
            values["segmentation_checkpoint"],
            values["refinement_checkpoint"],
            models.device,
            values["mock_mode"],
            values["threshold"],
            values["direction"],
            values["corruption_profile"],
            values["corruption_severity"],
            values["seed"],
            values["start_slice"],
            values["end_slice"],
            runtime_config.controller,
            runtime_config.stream.max_steps_since_full,
        )
    )
    if st.session_state.get("dashboard_fingerprint") != fingerprint:
        try:
            frames = build_dashboard_frames(
                record,
                runtime_config,
                direction=str(values["direction"]),
                corruption_profile=str(values["corruption_profile"]),
                corruption_severity=float(values["corruption_severity"]),
                seed=int(values["seed"]),
                start_slice=int(values["start_slice"]),
                end_slice=int(values["end_slice"]),
            )
            session = DashboardSession(
                runtime_config,
                frames,
                models,
                stream_metadata={
                    "direction": values["direction"],
                    "corruption_profile": values["corruption_profile"],
                    "corruption_severity": values["corruption_severity"],
                    "random_seed": values["seed"],
                    "start_slice": values["start_slice"],
                    "end_slice": values["end_slice"],
                },
            )
            session.process_next()
        except (DashboardValidationError, OSError, ValueError) as error:
            st.error(str(error))
            return
        st.session_state["dashboard_session"] = session
        st.session_state["dashboard_fingerprint"] = fingerprint
        st.session_state["dashboard_autoplay"] = False
    session = st.session_state["dashboard_session"]
    if not isinstance(session, DashboardSession):
        st.error("Dashboard session state is invalid. Use Reset session to recover.")
        return

    force_full = st.sidebar.button(
        "Force full inference",
        type="primary",
        width="stretch",
        disabled=not session.has_remaining,
    )
    reset_session = st.sidebar.button("Reset session", width="stretch")
    if force_full:
        session.force_full_next()
        st.session_state["dashboard_autoplay"] = False
        st.rerun()
    if reset_session:
        session.restart()
        st.session_state["dashboard_autoplay"] = False
        st.rerun()

    if bool(values["synthetic"]):
        st.warning(
            "Procedurally generated demonstration data — software validation only, not clinical data."
        )
    if models.mock_mode:
        st.error(MOCK_MODE_LABEL)
        st.caption(
            "The displayed pseudo-predictions test interface flow only and are not model outputs."
        )
    else:
        st.success(
            f"Real checkpoint inference · device `{models.device}` · "
            f"refiner {'enabled' if models.refinement is not None else 'disabled'}"
        )
    _playback_controls(session, float(values["speed"]))
    _render_frame_status(session.current_result)
    fallback = (
        session.frames[0].observed_center_slice
        if session.frames[0].observed_center_slice is not None
        else session.frames[0].image
    )
    _render_image_panels(session.current_result, fallback)
    _render_session_charts(session)
    _render_reconstruction(session, bool(values["show_3d"]))
    _render_exports(session, record.image_path)
    st.divider()
    st.caption(RESEARCH_DISCLAIMER)

    if st.session_state.get("dashboard_autoplay", False):
        if session.has_remaining:
            time.sleep(1.0 / max(float(values["speed"]), 0.5))
            session.view_position = len(session.results) - 1
            session.process_next()
            st.rerun()
        else:
            st.session_state["dashboard_autoplay"] = False
            st.success("Auto-play reached the configured end slice and stopped.")


if __name__ == "__main__":
    run_application()
