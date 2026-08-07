"""Shared command-line parsing and JSON output helpers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from echostream.config import EchoStreamConfig, load_config
from echostream.reproducibility import seed_everything, select_device


def config_argument_parser(description: str) -> argparse.ArgumentParser:
    """Create a parser with the standard required YAML configuration argument."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True, help="Path to a YAML configuration")
    return parser


def initialize(config_path: Path) -> tuple[EchoStreamConfig, str]:
    """Load configuration, seed all libraries, and return the selected device name."""
    config = load_config(config_path)
    seed_everything(config.seed, config.stream.deterministic_algorithms)
    device = select_device(config.stream.enable_cuda, config.stream.enable_mps)
    return config, str(device)


def print_json(payload: dict[str, Any]) -> None:
    """Print a stable human-readable JSON object to standard output."""
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))
