"""Configuration loading and error reporting tests."""

from pathlib import Path

import pytest

from echostream.config import ConfigurationError, load_config


def test_demo_config_has_requested_defaults() -> None:
    """The demo profile retains the required resource-conscious values."""
    config = load_config(Path("configs/demo.yaml"))
    assert config.seed == 42
    assert config.data.window_size == 5
    assert (config.data.image_height, config.data.image_width) == (128, 128)
    assert config.model.base_channels == 16
    assert config.training.batch_size == 2
    assert config.controller.abstain_quality_threshold == pytest.approx(0.25)


def test_unknown_configuration_key_is_rejected(tmp_path: Path) -> None:
    """A misspelled configuration key yields a location-aware error."""
    path = tmp_path / "bad.yaml"
    path.write_text("seed: 42\nmodel:\n  base_channelz: 8\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="base_channelz"):
        load_config(path)


def test_even_window_is_rejected(tmp_path: Path) -> None:
    """Cross-field validation rejects invalid even context windows."""
    path = tmp_path / "bad.yaml"
    path.write_text("data:\n  window_size: 4\nstream:\n  window_size: 4\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="positive odd"):
        load_config(path)


def test_fixed_corruption_schedule_loads_from_yaml(tmp_path: Path) -> None:
    """Nested fixed-schedule entries are strictly typed and retain their slice metadata."""
    path = tmp_path / "schedule.yaml"
    path.write_text(
        "corruption:\n"
        "  fixed_schedule:\n"
        "    - slice_index: 3\n"
        "      mode: slice_dropout\n"
        "      severity: 0.75\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert len(config.corruption.fixed_schedule) == 1
    entry = config.corruption.fixed_schedule[0]
    assert entry.slice_index == 3
    assert entry.mode == "slice_dropout"
    assert entry.severity == pytest.approx(0.75)
