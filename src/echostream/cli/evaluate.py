"""Compare four segmentation/streaming systems on held-out volumes."""

from __future__ import annotations

from collections.abc import Sequence

from echostream.cli.common import config_argument_parser, initialize, print_json
from echostream.evaluation.research import EvaluationRunner


def main(argv: Sequence[str] | None = None) -> int:
    """Run the complete research evaluation and print its artifact locations."""
    parser = config_argument_parser(__doc__ or "Evaluate models")
    parser.add_argument("--segmentation-checkpoint", required=True)
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--refiner-checkpoint", required=True)
    parser.add_argument("--name", required=True)
    arguments = parser.parse_args(argv)
    config, device_name = initialize(arguments.config)
    artifacts = EvaluationRunner(
        config=config,
        segmentation_checkpoint=arguments.segmentation_checkpoint,
        baseline_checkpoint=arguments.baseline_checkpoint,
        refiner_checkpoint=arguments.refiner_checkpoint,
        name=arguments.name,
        device=device_name,
    ).run()
    print_json(
        {
            "device": device_name,
            "output_directory": artifacts.output_directory,
            "summary": artifacts.summary,
            "figures": len(artifacts.figures),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
