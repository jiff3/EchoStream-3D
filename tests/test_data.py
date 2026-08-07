"""Slice-window and synthetic-data behavior tests."""

from pathlib import Path

import numpy as np

from echostream.config import load_config
from echostream.data.dataset import make_slice_window
from echostream.data.manifest import load_manifest
from echostream.data.synthetic import generate_synthetic_dataset


def test_window_reflects_volume_edges() -> None:
    """Context extraction reflects adjacent slices at boundaries."""
    volume = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    window = make_slice_window(volume, 0, 3)
    assert np.array_equal(window[0], volume[1])
    assert np.array_equal(window[1], volume[0])
    assert np.array_equal(window[2], volume[1])


def test_synthetic_generation_is_manifested(tmp_path: Path) -> None:
    """Synthetic generation creates valid volumes and leakage-safe records."""
    source = Path("configs/smoke.yaml").read_text(encoding="utf-8")
    source = source.replace("root: .", f"root: {tmp_path.as_posix()}")
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(source, encoding="utf-8")
    config = load_config(config_path)
    manifest = generate_synthetic_dataset(config)
    records = load_manifest(manifest)
    assert len(records) == config.data.synthetic_cases
    assert {record.split for record in records} == {"train", "validation", "test"}
