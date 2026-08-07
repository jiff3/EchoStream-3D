"""Train the lightweight propagated-mask refinement model."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from echostream.cli.common import config_argument_parser, initialize, print_json
from echostream.reproducibility import select_device
from echostream.training.refinement import train_refinement_run


def main(argv: Sequence[str] | None = None) -> int:
    """Run the refinement-model training CLI."""
    parser = config_argument_parser(__doc__ or "Train refiner")
    parser.add_argument(
        "--run-name",
        default="refiner_run",
        help="Artifact run name; defaults to refiner_run",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Checkpoint whose optimizer, scheduler, and epoch state should resume",
    )
    arguments = parser.parse_args(argv)
    config, device_name = initialize(arguments.config)
    device = select_device(config.stream.enable_cuda, config.stream.enable_mps)
    result = train_refinement_run(
        config,
        device,
        run_name=arguments.run_name,
        resume_from=arguments.resume,
    )
    print_json(
        {
            "best_checkpoint": result.best_checkpoint,
            "best_validation_dice": result.best_validation_dice,
            "device": device_name,
            "epochs_completed": result.epochs_completed,
            "last_checkpoint": result.last_checkpoint,
            "parameter_count": result.parameter_count,
            "run_directory": result.run_directory,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
