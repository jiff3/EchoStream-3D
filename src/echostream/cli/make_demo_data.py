"""Generate deterministic synthetic NIfTI data and its case manifest."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from echostream.cli.common import config_argument_parser, initialize, print_json
from echostream.data.synthetic import generate_synthetic_dataset


def main(argv: Sequence[str] | None = None) -> int:
    """Run the synthetic dataset generator CLI."""
    parser = config_argument_parser(__doc__ or "Generate demo data")
    parser.add_argument(
        "--output",
        type=Path,
        help="Raw-data output directory; defaults to paths.raw_data",
    )
    arguments = parser.parse_args(argv)
    config, device = initialize(arguments.config)
    manifest = generate_synthetic_dataset(config, arguments.output)
    print_json(
        {
            "cases": config.data.synthetic_cases,
            "device": device,
            "manifest": manifest,
            "output": config.paths.resolve(config.paths.raw_data)
            if arguments.output is None
            else arguments.output.resolve(),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
