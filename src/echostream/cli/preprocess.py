"""Preprocess manifest NIfTI volumes into compact model-ready arrays."""

from __future__ import annotations

from collections.abc import Sequence

from echostream.cli.common import config_argument_parser, initialize, print_json
from echostream.data.preprocessing import directory_size_bytes, preprocess_dataset


def main(argv: Sequence[str] | None = None) -> int:
    """Run the dataset preprocessing CLI."""
    parser = config_argument_parser(__doc__ or "Preprocess data")
    arguments = parser.parse_args(argv)
    config, device = initialize(arguments.config)
    manifest = preprocess_dataset(config)
    size_bytes = directory_size_bytes(config.paths.resolve(config.paths.processed_data))
    print_json(
        {
            "device": device,
            "disk_usage_mb": round(size_bytes / 1024**2, 3),
            "processed_manifest": manifest,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
