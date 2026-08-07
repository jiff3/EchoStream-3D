"""Benchmark local segmentation latency, throughput, parameters, and memory."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from echostream.cli.common import config_argument_parser, initialize, print_json
from echostream.evaluation.benchmark import benchmark_model, benchmark_refinement_model
from echostream.models.inference import RefinementPredictor, SegmentationPredictor
from echostream.reproducibility import select_device


def main(argv: Sequence[str] | None = None) -> int:
    """Run the configured model benchmark CLI."""
    parser = config_argument_parser(__doc__ or "Benchmark model")
    parser.add_argument("--segmentation-checkpoint", required=True)
    parser.add_argument("--refiner-checkpoint", required=True)
    arguments = parser.parse_args(argv)
    config, _ = initialize(arguments.config)
    device = select_device(config.stream.enable_cuda, config.stream.enable_mps)
    segmentation = SegmentationPredictor(
        arguments.segmentation_checkpoint,
        device=device,
        threshold=config.evaluation.threshold,
    )
    refiner = RefinementPredictor(
        arguments.refiner_checkpoint,
        device=device,
        threshold=config.evaluation.threshold,
    )
    sample = torch.zeros(
        1,
        segmentation.window_size,
        config.data.image_height,
        config.data.image_width,
    )
    segmentation_result = benchmark_model(
        segmentation.model,
        sample,
        device,
        config.evaluation.warmup_runs,
        config.evaluation.benchmark_runs,
    )
    refinement_image = torch.zeros(1, 1, config.data.image_height, config.data.image_width)
    refinement_probability = torch.full_like(refinement_image, 0.5)
    refinement_result = benchmark_refinement_model(
        refiner.model,
        refinement_image,
        refinement_probability,
        device,
        config.evaluation.warmup_runs,
        config.evaluation.benchmark_runs,
    )
    segmentation_result["checkpoint_size_bytes"] = segmentation.checkpoint_path.stat().st_size
    refinement_result["checkpoint_size_bytes"] = refiner.checkpoint_path.stat().st_size
    print_json(
        {
            "batch_size": 1,
            "device": str(device),
            "segmentation": segmentation_result,
            "refiner": refinement_result,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
