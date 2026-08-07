"""Persistence for complete streaming inference sessions and decision timelines."""

from __future__ import annotations

import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from echostream.types import StreamAction, StreamSessionSummary


def _timeline(summary: StreamSessionSummary, path: Path) -> None:
    colors = {
        StreamAction.FULL.value: (45, 110, 210),
        StreamAction.REFINE.value: (240, 155, 45),
        StreamAction.REUSE.value: (55, 165, 90),
        StreamAction.ABSTAIN.value: (210, 65, 65),
    }
    width = max(640, summary.frame_count * 12)
    height = 180
    margin = 28
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    usable_width = width - 2 * margin
    column_width = usable_width / summary.frame_count
    for index, result in enumerate(summary.results):
        left = int(margin + index * column_width)
        right = max(left + 1, int(margin + (index + 1) * column_width))
        draw.rectangle((left, 45, right, 125), fill=colors[result.decision.action.value])
    quality_points = [
        (
            int(margin + (index + 0.5) * column_width),
            int(125 - 75 * result.quality.score),
        )
        for index, result in enumerate(summary.results)
    ]
    if len(quality_points) > 1:
        draw.line(quality_points, fill=(20, 20, 20), width=2)
    draw.text(
        (margin, 8), f"{summary.case_id}: action timeline; black line = quality", fill="black"
    )
    legend_x = margin
    for action in StreamAction:
        draw.rectangle((legend_x, 145, legend_x + 12, 157), fill=colors[action.value])
        draw.text((legend_x + 17, 143), action.value, fill="black")
        legend_x += 105
    canvas.save(path, format="PNG", optimize=True)


def save_stream_session(
    summary: StreamSessionSummary,
    probability_volume: np.ndarray,
    predicted_mask: np.ndarray,
    validity_mask: np.ndarray,
    output_directory: str | Path,
) -> Path:
    """Save frame CSV, JSON summary, reconstructed volumes, and decision timeline."""
    if summary.session_id is None or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", summary.session_id
    ):
        raise ValueError("session_id must be filesystem-safe and begin with an alphanumeric")
    if not (
        probability_volume.shape == predicted_mask.shape == validity_mask.shape
        and probability_volume.ndim == 3
    ):
        raise ValueError("Session volumes must have matching three-dimensional shapes")
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, object]] = []
    for result in summary.results:
        latency = result.component_latencies
        rows.append(
            {
                "case_id": result.frame.case_id,
                "slice_index": result.frame.slice_index,
                "timestamp": result.frame.timestamp,
                "action": result.decision.action.value,
                "reason_code": result.decision.reason_code,
                "reason": result.decision.explanation or result.decision.reason,
                "quality_score": result.quality.score,
                "change_score": result.decision.change_score,
                "entropy": (
                    None if result.uncertainty is None else result.uncertainty.mean_entropy
                ),
                "registration_error": result.decision.registration_error,
                "registration_valid": result.decision.registration_valid,
                "dice": result.dice,
                "prediction_valid": result.prediction_valid,
                "total_latency_ms": latency.total_ms,
                "quality_latency_ms": latency.quality_ms,
                "propagation_latency_ms": latency.propagation_ms,
                "controller_latency_ms": latency.controller_ms,
                "segmentation_latency_ms": latency.segmentation_ms,
                "refinement_latency_ms": latency.refinement_ms,
                "uncertainty_latency_ms": latency.uncertainty_ms,
                "corruptions_applied": ";".join(result.frame.applied_corruptions),
            }
        )
    pd.DataFrame(rows).to_csv(output / "frame_results.csv", index=False)
    payload = {
        "session_id": summary.session_id,
        "case_id": summary.case_id,
        "number_of_frames": summary.frame_count,
        "action_counts": summary.action_counts,
        "abstention_rate": summary.abstention_rate,
        "full_inference_rate": summary.full_inference_rate,
        "reuse_rate": summary.reuse_rate,
        "refinement_rate": summary.refinement_rate,
        "median_latency_ms": summary.median_latency_ms,
        "p95_latency_ms": summary.p95_latency_ms,
        "mean_quality": summary.mean_quality,
        "mean_entropy": summary.mean_entropy,
        "valid_frame_dice": summary.valid_frame_dice,
        "peak_process_memory_mb": summary.peak_rss_mb,
    }
    (output / "session_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    np.savez_compressed(
        output / "probability_volume.npz",
        probability=probability_volume.astype(np.float32),
        validity=validity_mask.astype(np.uint8),
    )
    affine = np.eye(4, dtype=np.float32)
    nib.save(
        nib.Nifti1Image(predicted_mask.astype(np.uint8), affine),
        output / "predicted_mask.nii.gz",
    )
    nib.save(
        nib.Nifti1Image(validity_mask.astype(np.uint8), affine),
        output / "validity_mask.nii.gz",
    )
    _timeline(summary, output / "decision_timeline.png")
    return output
