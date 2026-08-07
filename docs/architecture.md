# Architecture

EchoStream-3D uses a `src` layout with the import package `echostream`. Data, models, controller policy, orchestration, evaluation, and browser presentation are separated so streaming inference does not import training and important interface behavior can be tested without launching Streamlit.

## End-to-end data flow

```mermaid
flowchart TD
    A["Raw paired NIfTI or NPZ"] --> B["Manifest validation"]
    B --> C["Patient-level split"]
    C --> D["One-case preprocessing"]
    D --> E["Processed NPZ and metadata"]
    E --> F["SliceWindowDataset"]
    F --> G["UNet2D / UNet25D training"]
    F --> H["MaskRefiner training data"]
    G --> I["Versioned checkpoints"]
    H --> I
    E --> J["VolumeStreamSimulator"]
    I --> K["StreamingInferenceEngine"]
    J --> K
    K --> L["Frame results and 3D reconstruction"]
    L --> M["EvaluationRunner"]
    L --> N["Streamlit dashboard"]
```

Ground truth travels from processed data to losses and evaluation only. It is included in simulated frames for scoring but never supplied to segmentation, propagation, quality, uncertainty, or controller decisions.

## Core configuration and records

### `echostream.config`

Frozen dataclasses cover project paths, dataset and augmentation settings, preprocessing, segmentation/refinement architectures and training, stream simulation, corruptions, quality, controller, evaluation, and application behavior. `load_config` recursively constructs these values from YAML, rejects unknown keys, reports the setting path in type errors, validates ranges and cross-field constraints, and resolves paths with `pathlib`.

Profiles are intentionally distinct:

- `configs/smoke.yaml`: minimal deterministic CPU integration work.
- `configs/demo.yaml`: resource-conscious 128 x 128 local demonstration.
- `configs/research.yaml`: local-machine-safe patient-level splits and full robustness analysis.

### `echostream.types`

Shared dataclasses form stable subsystem boundaries: `CaseRecord`, `PreprocessedCaseMetadata`, `StreamFrame`, `QualityMetrics`, `UncertaintyMetrics`, `ControllerDecision`, `StreamFrameResult`, and `StreamSessionSummary`. `StreamAction` constrains actions to full, refine, reuse, and abstain. Array aliases document expected probability and validity dtypes.

### `echostream.reproducibility`

Central seeding configures Python, NumPy, PyTorch CPU/accelerators, deterministic-algorithm behavior, and DataLoader workers. Device selection chooses enabled CUDA, then enabled Apple MPS, then CPU, without assuming an accelerator.

### `echostream.resources`

`audit_project_resources` measures configured raw, processed, and artifact directories, estimates preprocessing output when the raw manifest exists, inspects checkpoint model-state parameter counts and sizes, reads process resident/peak memory, and emits fixed safety warnings. The audit is observational: it does not delete, compress, or move data.

## Data package

### `data.io`

Loads NIfTI, NPZ, and NPY volumes through one typed contract. NIfTI loads preserve spacing and affine information. Shape inspection uses headers or memory mapping when possible.

### `data.synthetic`

Creates deterministic demonstration cases using NumPy/SciPy only and writes paired compressed NIfTI files. Generation composes smooth anatomy-like fields, irregular structures, texture, speckle, attenuation, gain, blur, shadows/dropout, and slice motion. It also creates the initial finalized manifest.

### `data.manifest`

Scans case directories, parses CSV manifests, validates files, dimensionality, shapes, finiteness, integer labels, foreground presence, identifiers, and split isolation. Patient-level assignment preserves explicit splits and writes split seed/count metadata.

### `data.preprocessing`

Processes one case at a time. It performs safe finite replacement, percentile normalization, canonical axis movement, optional depth crop, slice-wise image/mask resizing, dtype conversion, source fingerprinting, compressed archive writing, reuse of unchanged outputs, and projected-size warning.

### `SliceWindowDataset`

`echostream.data.dataset.SliceWindowDataset` is responsible for exposing center-slice learning samples without preloading the corpus. It indexes processed cases and slice positions, opens a case on demand, maintains at most the configured LRU cache, constructs an odd edge/reflection-padded window, returns the center mask, supports foreground-aware stochastic training selection, applies one consistent geometric transform to all window channels and the target, applies image-only intensity effects consistently where appropriate, and keeps validation/test sampling uniform and augmentation-free. Its public item contract is `image`, `target`, `case_id`, and `slice_index`.

## Models and inference APIs

### `UNet2D`

`echostream.models.segmentation.UNet2D` is the public independent center-slice baseline. It accepts `[B, 1, H, W]`, inherits the shared four-level `CompactUNet`, and returns `[B, C, H, W]` logits. It isolates the value of adjacent-slice context while retaining the same normalization, activation, decoder, initialization, and parameter-budget machinery. `IndependentUNet2D` remains the descriptive compatibility base class.

### `UNet25D`

`echostream.models.segmentation.UNet25D` is responsible for segmenting the center slice from an odd adjacent-slice window treated as channels. It validates the window width and tensor shape, uses four encoder levels, a bottleneck capped at 256 channels, bilinear decoding with skips, and enforces the configured trainable-parameter ceiling during construction.

### `MaskRefiner`

`echostream.models.refinement.MaskRefiner` is responsible for correcting a propagated probability using the current observed image. It validates its two `[B, 1, H, W]` inputs, converts the propagated probability to a stable residual-logit baseline, predicts a local correction with three to five small group-normalized residual blocks, returns corrected logits, and enforces the refinement parameter ceiling.

### `models.inference`

`SegmentationPredictor` and `RefinementPredictor` load local checkpoints, validate their model types/configuration, reconstruct architectures without importing training, run under `torch.inference_mode`, validate normalization and shapes, and return logits, probabilities, masks, latency, and device information. Segmentation optionally enables Monte Carlo dropout. Checkpoint discovery is explicit and constrained to compatible local run metadata.

## Training package

### `training.losses`

Implements binary BCE-plus-soft-Dice and multiclass cross-entropy-plus-soft-Dice with finite empty-mask behavior.

### `training.segmentation`

Builds deterministic datasets/loaders, runs AdamW optimization and validation, applies optional cosine scheduling, AMP on supported devices, gradient clipping and early stopping, saves best/last resumable checkpoints, writes CSV history and JSON configuration/summary, and bounds saved validation examples.

### `training.refinement`

Creates mask-perturbation samples, runs the analogous refinement optimization/checkpoint lifecycle, and optionally uses a segmentation checkpoint where its training setup requires it. Perturbations are seeded and restricted to training data.

### `training.engine` and `training.visualization`

The generic engine provides compact reusable optimization/checkpoint primitives used by focused tests and experiments. Visualization renders a bounded validation panel containing the center image, truth, probability, thresholded result, and error overlay.

## Quality and corruption package

### `ImageQualityAssessor`

`echostream.quality.assessment.ImageQualityAssessor` is responsible for deterministic, neural-network-free per-slice quality analysis. It validates normalized 2D input, computes contrast, gradient, edge, darkness, saturation, near-constant, missing-line, previous-slice difference, and optional speckle measurements, converts configured penalties into a bounded score, and returns every constituent metric for explanations.

### `quality.uncertainty`

Computes normalized binary entropy maps and summary values, confidence margin, optional Monte Carlo variance, and deterministic/MC disagreement.

### `quality.corruptions`

`StreamingCorruptionEngine` owns a seeded schedule and applies clean, random, fixed, or combined per-frame perturbations while preserving `[0, 1]`. It records applied corruption names. Supported primitives include speckle, noise, blur, gain, gamma, translation, shadows, dropout/bands, whole-slice loss, and clipping.

## Streaming package

### `VolumeStreamSimulator`

Loads one processed case, establishes forward/reverse and bounded physical slice order, constructs clean windows, applies deterministic corruption to observed windows, derives timestamps from configured frame intervals, and yields `StreamFrame` records. It retains clean/observed centers and optional truth separately.

### `PhaseCorrelationPropagator`

`echostream.streaming.propagation.PhaseCorrelationPropagator` is responsible for estimating previous-to-current 2D translation with phase cross-correlation and applying it to the previous probability map with bilinear constant-fill shifting. It detects blank inputs and nonfinite results, enforces translation and registration-error limits, clips probabilities, prevents boundary wrap, and returns a safe invalid `PropagatedPrediction` instead of leaking registration exceptions into the stream.

### `streaming.temporal`

Calculates probability and binary disagreement, foreground-area change, centroid displacement, boundary change, and sudden appearance/disappearance using only current candidates and prior state.

### `AdaptiveController`

`echostream.streaming.controller.AdaptiveController` is responsible only for policy, not inference. It receives a `ControllerObservation`, applies the documented priority-ordered YAML thresholds, and returns a `ControllerDecision` containing action, stable reason code, human explanation, all threshold comparisons, and decision confidence. It is deterministic and supports replay/sweep utilities.

### `StreamingInferenceEngine`

`echostream.streaming.engine.StreamingInferenceEngine` is the state owner and frame orchestrator. It holds segmentation and optional refinement predictors, propagator, quality assessor, controller, previous observed slice/probability, per-case reconstruction arrays, validity, frame records, and process statistics. For each frame it times quality, propagation, controller, selected inference action, uncertainty, and total work with `perf_counter_ns`; prevents reuse after invalid registration; preserves abstention as invalid/NaN; applies the mask threshold; updates state; and returns a complete `StreamFrameResult`. It resets when case identity changes, supports forced full inference and clearing prior prediction, and converts unavailable refinement into an explained full fallback.

### `streaming.session` and `streaming.pipeline`

Session serialization writes frame CSV, summary JSON, compressed probability volume, NIfTI prediction and validity masks, and decision timeline. `StreamProcessor` is a small convenience facade for one-off window processing; the stateful engine is the authoritative full-volume implementation.

## Evaluation package

### `EvaluationRunner`

`echostream.evaluation.research.EvaluationRunner` is responsible for binding one configuration, three required checkpoints, evaluation name, and optional device into a reproducible evaluation invocation. `run()` validates all inputs, delegates the measured four-system experiment, and returns `EvaluationArtifacts` paths. It never creates substitute data or model results when required inputs are missing.

### Evaluation modules

- `evaluation.systems`: executes the independent, always-full, propagation/reuse, and adaptive system definitions after model warm-up.
- `evaluation.metrics`: overlap, classification, area, Hausdorff, symmetric-surface, and surface-Dice metrics with explicit empty-mask behavior.
- `evaluation.temporal`: volume-level temporal consistency and flicker measurements.
- `evaluation.reliability`: calibration bins/ECE, Brier, NLL, entropy-error correlation, and risk-coverage/selective-Dice curves.
- `evaluation.statistics`: descriptive statistics, latency percentiles, and seeded bootstrap confidence intervals.
- `evaluation.thresholds`: candidate caching, threshold-grid creation, and controller replay.
- `evaluation.pareto`: objective-aware Pareto-front identification.
- `evaluation.benchmark`: warmed batch-one latency, FPS, parameter, and memory measurement.
- `evaluation.figures`: deterministic saved plots and explicit empty-data messages.
- `evaluation.research`: case/frame aggregation, robustness degradation, finite-output validation, artifact writing, and evaluation summary.

## Application layer

`echostream.app.dashboard` contains checkpoint/path validation, session state transitions, deterministic mock inference, frame/session export building, in-memory compressed NIfTI/NPZ serialization, synthetic provenance detection, chart rows, and bounded marching-cubes preparation. These functions do not import Streamlit. `app/streamlit_app.py` supplies cached model/case loading, sidebar controls, playback, panels, warnings, live charts, 3D visualization, and downloads.

Mock mode is never passed through the trained predictor path and is labelled in the UI and exported report. Synthetic provenance also receives a visible label.

## CLI and packaging

`echostream.cli.common` loads YAML, seeds the process, selects a device, and formats JSON. Focused modules implement data generation, manifest creation, preprocessing, segmentation/refinement training, streaming, evaluation, benchmark, and resource-audit entry points. The same functions are available through `python -m echostream.cli.<name>` and scripts declared in `pyproject.toml`.

Hatchling builds only `src/echostream`; `py.typed` advertises inline types. Runtime and development dependencies are separated, PyTorch has no platform-specific package pin, and Python support is bounded to 3.11/3.12. Ruff checks source/tests/app, mypy strictly checks package source with narrowly scoped third-party import exclusions, and pytest uses a repository-local ignored base temp directory.

## Storage and artifact boundaries

Generated content is intentionally outside the installable package:

```text
data/raw/                       source volumes
data/processed/                 canonical case archives
data/manifests/                 raw/processed manifests and split metadata
artifacts/runs/<name>/          training configurations, histories, checkpoints
artifacts/streams/<id>/         frame records and reconstructed volumes
artifacts/evaluations/<name>/   tables, summary, and figures
```

Git and Docker contexts exclude generated data and checkpoints. The Docker image creates non-root mount points at `/workspace/data` and `/workspace/artifacts`; the host remains responsible for persistence, backup, permissions, and dataset licensing.
