"""Report local EchoStream storage, checkpoint, model, and memory usage."""

from __future__ import annotations

from collections.abc import Sequence

from echostream.cli.common import config_argument_parser, initialize, print_json
from echostream.resources import MIB, audit_project_resources


def main(argv: Sequence[str] | None = None) -> int:
    """Run the resource audit and print a structured JSON report."""
    parser = config_argument_parser(__doc__ or "Audit local resources")
    parser.add_argument(
        "--memory-warning-mb",
        type=float,
        default=7168.0,
        help="Warn when peak process memory exceeds this many MiB",
    )
    arguments = parser.parse_args(argv)
    config, device = initialize(arguments.config)
    report = audit_project_resources(
        config,
        memory_warning_bytes=int(arguments.memory_warning_mb * MIB),
    )
    print_json({"device": device, **report.to_dict()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
