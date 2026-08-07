"""Scan paired raw case directories, validate them, and create a manifest."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from echostream.cli.common import config_argument_parser, initialize, print_json
from echostream.data.manifest import (
    finalize_manifest,
    load_manifest,
    save_manifest,
    scan_raw_directory,
    validate_manifest_records,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Run raw-directory validation, optional splitting, and manifest creation."""
    parser = config_argument_parser(__doc__ or "Create manifest")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        help="Directory containing one image/label subdirectory per case",
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        help="Validate and finalize an existing CSV instead of scanning raw directories",
    )
    parser.add_argument("--output", type=Path, help="Output CSV manifest path")
    parser.add_argument(
        "--labels-optional",
        action="store_true",
        help="Permit cases without label volumes for inference-only manifests",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="Leave split fields empty instead of assigning patient-level splits",
    )
    arguments = parser.parse_args(argv)
    config, _ = initialize(arguments.config)
    if arguments.raw_dir is not None and arguments.input_manifest is not None:
        parser.error("--raw-dir and --input-manifest are mutually exclusive")
    raw_dir = config.paths.resolve(config.paths.raw_data)
    if arguments.raw_dir is not None:
        raw_dir = arguments.raw_dir.resolve()
    output = (
        config.paths.resolve(config.paths.manifests) / config.data.manifest_name
        if arguments.output is None
        else arguments.output.resolve()
    )
    if arguments.input_manifest is None:
        records = scan_raw_directory(
            raw_dir,
            labels_required=not arguments.labels_optional,
        )
        source: Path = raw_dir
    else:
        source = arguments.input_manifest.resolve()
        records = load_manifest(source)
        validate_manifest_records(records, labels_required=not arguments.labels_optional)
    if arguments.no_split:
        manifest = save_manifest(records, output)
        counts: dict[str, int] = {"unassigned": len(records)}
    else:
        manifest = finalize_manifest(
            records,
            output,
            train_fraction=config.data.train_fraction,
            validation_fraction=config.data.validation_fraction,
            test_fraction=config.data.test_fraction,
            seed=config.seed,
        )
        counts = dict(Counter(record.split for record in load_manifest(manifest)))
    print_json(
        {
            "case_count": len(records),
            "manifest": manifest,
            "source": source,
            "seed": config.seed,
            "split_counts": counts,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
