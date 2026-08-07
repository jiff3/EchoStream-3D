"""Train an independent 2D baseline or lightweight 2.5D U-Net."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

from echostream.cli.common import config_argument_parser, initialize, print_json
from echostream.models.segmentation import SegmentationModelType
from echostream.reproducibility import select_device
from echostream.training.segmentation import train_segmentation_run


def main(argv: Sequence[str] | None = None) -> int:
    """Run segmentation training with run-scoped checkpoints and history."""
    parser = config_argument_parser(__doc__ or "Train segmentation")
    parser.add_argument(
        "--model",
        choices=("unet25d", "unet2d"),
        default="unet25d",
        help="Segmentation architecture",
    )
    parser.add_argument(
        "--run-name",
        help="Artifact run name; defaults to <model>_run",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Checkpoint whose model, optimizer, scheduler, and epoch state should resume",
    )
    arguments = parser.parse_args(argv)
    config, device_name = initialize(arguments.config)
    device = select_device(config.stream.enable_cuda, config.stream.enable_mps)
    model_type = cast(SegmentationModelType, arguments.model)
    run_name = arguments.run_name or f"{model_type}_run"
    result = train_segmentation_run(
        config,
        device,
        model_type=model_type,
        run_name=run_name,
        resume_from=arguments.resume,
    )
    print_json(
        {
            "best_checkpoint": result.best_checkpoint,
            "best_validation_dice": result.best_validation_dice,
            "device": device_name,
            "epochs_completed": result.epochs_completed,
            "history": result.history_path,
            "last_checkpoint": result.last_checkpoint,
            "parameters": result.parameter_count,
            "run_directory": result.run_directory,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
