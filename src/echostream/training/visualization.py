"""Compact validation contact-sheet generation without experiment services."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _grayscale_rgb(values: np.ndarray) -> np.ndarray:
    clean = np.clip(np.nan_to_num(values.astype(np.float32)), 0.0, 1.0)
    channel = np.rint(clean * 255.0).astype(np.uint8)
    return np.repeat(channel[..., None], 3, axis=2)


def save_validation_figure(
    center_slice: np.ndarray,
    target: np.ndarray,
    probability: np.ndarray,
    prediction: np.ndarray,
    path: str | Path,
) -> Path:
    """Save five labeled panels: image, target, probability, prediction, and errors."""
    arrays = (center_slice, target, probability, prediction)
    if any(array.ndim != 2 for array in arrays):
        raise ValueError("Validation figure inputs must all be two-dimensional")
    if any(array.shape != center_slice.shape for array in arrays[1:]):
        raise ValueError("Validation figure inputs must have matching shapes")
    target_bool = target > 0
    prediction_bool = prediction > 0
    error_overlay = _grayscale_rgb(center_slice)
    false_positive = np.logical_and(prediction_bool, ~target_bool)
    false_negative = np.logical_and(~prediction_bool, target_bool)
    error_overlay[false_positive] = np.array([255, 40, 40], dtype=np.uint8)
    error_overlay[false_negative] = np.array([40, 120, 255], dtype=np.uint8)
    panels = [
        _grayscale_rgb(center_slice),
        _grayscale_rgb(target_bool.astype(np.float32)),
        _grayscale_rgb(probability),
        _grayscale_rgb(prediction_bool.astype(np.float32)),
        error_overlay,
    ]
    titles = ("center slice", "ground truth", "probability", "thresholded", "error overlay")
    height, width = center_slice.shape
    title_height = 20
    canvas = Image.new("RGB", (width * len(panels), height + title_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (panel, title) in enumerate(zip(panels, titles, strict=True)):
        canvas.paste(Image.fromarray(panel, mode="RGB"), (index * width, title_height))
        draw.text((index * width + 3, 3), title, fill="black")
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)
    return output


def save_refinement_figure(
    center_slice: np.ndarray,
    propagated_probability: np.ndarray,
    target: np.ndarray,
    refined_probability: np.ndarray,
    path: str | Path,
    *,
    threshold: float = 0.5,
) -> Path:
    """Save image, imperfect prior, target, refined probability, and error panels."""
    arrays = (center_slice, propagated_probability, target, refined_probability)
    if any(array.ndim != 2 for array in arrays):
        raise ValueError("Refinement figure inputs must all be two-dimensional")
    if any(array.shape != center_slice.shape for array in arrays[1:]):
        raise ValueError("Refinement figure inputs must have matching shapes")
    target_bool = target > 0
    predicted_bool = refined_probability >= threshold
    error_overlay = _grayscale_rgb(center_slice)
    error_overlay[np.logical_and(predicted_bool, ~target_bool)] = np.array(
        [255, 40, 40], dtype=np.uint8
    )
    error_overlay[np.logical_and(~predicted_bool, target_bool)] = np.array(
        [40, 120, 255], dtype=np.uint8
    )
    panels = [
        _grayscale_rgb(center_slice),
        _grayscale_rgb(propagated_probability),
        _grayscale_rgb(target_bool.astype(np.float32)),
        _grayscale_rgb(refined_probability),
        error_overlay,
    ]
    titles = ("image", "prior", "target", "refined", "errors")
    height, width = center_slice.shape
    title_height = 20
    canvas = Image.new("RGB", (width * len(panels), height + title_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (panel, title) in enumerate(zip(panels, titles, strict=True)):
        canvas.paste(Image.fromarray(panel, mode="RGB"), (index * width, title_height))
        draw.text((index * width + 3, 3), title, fill="black")
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)
    return output
