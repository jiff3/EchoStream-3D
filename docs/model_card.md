# EchoStream-3D Model Card

## Model identification

- Project: EchoStream-3D
- Software version: 0.1.0
- Components: independent 2D U-Net, lightweight 2.5D U-Net, mask refiner, deterministic quality assessor, phase-correlation propagator, uncertainty estimator, and rule-based adaptive controller
- License: MIT for repository source code
- Status: research prototype

This card describes the model family and pipeline contract. A trained run should retain its own `config.yaml`, `summary.json`, checkpoint metadata, source revision, dataset provenance, and evaluation outputs. The repository does not distribute a clinically validated checkpoint.

## Intended research use

EchoStream-3D is intended for local, retrospective research on incremental segmentation of ordered ultrasound slices. Appropriate uses include:

- testing 2D versus adjacent-slice segmentation context;
- studying full/refine/reuse/abstain controller behavior;
- measuring quality, uncertainty, temporal consistency, calibration, robustness, latency, and memory;
- validating data, training, streaming, export, and dashboard software with procedurally generated volumes;
- forming hypotheses for later, independently governed studies on real data.

Users are expected to select task-specific data, labels, thresholds, validation protocols, and human oversight.

## Out-of-scope use

Do not use EchoStream-3D for:

- diagnosis, treatment, triage, prognosis, screening, or patient management;
- autonomous acquisition guidance or scanner control;
- replacing a clinician, sonographer, physicist, or safety review;
- claims of clinical accuracy, robustness, fairness, calibration, efficacy, or regulatory compliance based on synthetic data;
- deployment on a new anatomy, scanner, institution, demographic group, or protocol without representative validation;
- processing identifiable data without authorization and suitable security controls.

An abstention or quality warning is a software reliability signal, not a medical recommendation.

## Training-data description

No pretrained weights or real medical data are bundled. Checkpoints are produced locally from the configured processed manifest.

The built-in generator creates demonstration volumes with smooth backgrounds, irregular ellipsoids, correlated texture, speckle, depth attenuation, gain changes, blur, optional shadows/dropout, slice motion, and matching binary masks. Refinement training creates imperfect probability-like masks from labelled training slices through controlled morphology, translation, smoothing, holes, component changes, false positives, and noise.

For a real study, the checkpoint owner must document source datasets, collection sites, devices, anatomy, inclusion/exclusion criteria, label protocol and raters, patient-group splitting, demographics where legally and ethically appropriate, preprocessing, and license/governance terms.

### Synthetic-data warning

Synthetic cases are demonstration and software-validation data. They are not clinical ultrasound, are not sampled from a patient population, and cannot establish external validity or clinical performance. A low synthetic error may reflect the simplicity of generated shapes rather than meaningful segmentation ability.

## Input and output

Processed intensities must be finite and normalized to `[0, 1]` with shape `(depth, height, width)`. The independent baseline receives `[B, 1, H, W]`; the 2.5D model receives `[B, window_size, H, W]`, normally five channels. The refiner receives current intensity and propagated probability as two aligned channels.

Segmentation predictors return logits, probabilities, thresholded binary or multiclass masks, latency, and device information. The stream engine reconstructs:

- a float probability volume, with NaN on abstained frames;
- a segmentation mask volume;
- a separate validity volume;
- frame-level decisions, reasons, quality, uncertainty, registration, corruption, metric, and latency records.

Ground truth is available to evaluation but is never passed into inference or controller decisions.

## Architecture and parameter controls

The four-level U-Nets use group normalization, SiLU activations, skip connections, spatial dropout, bilinear upsampling, and Kaiming initialization. The demo segmentation profile enforces fewer than five million trainable parameters. The residual refiner uses three to five blocks and enforces fewer than 250,000 parameters. Exact counts are stored in run summaries and can be checked with `echostream-resource-audit`.

Phase correlation handles translation only. Input quality and the controller are deterministic, non-neural components whose thresholds are loaded from YAML and included in session records.

## Metrics

The framework can report:

- segmentation: Dice, IoU, precision, recall, specificity, pixel accuracy, foreground-area error;
- surfaces: 95th-percentile Hausdorff distance, average symmetric surface distance, surface Dice;
- temporal behavior: consecutive probability/mask differences, volume variation, centroid displacement, flicker, invalid frames, sudden appearance/disappearance, consistency conditioned on reference change;
- reliability: expected calibration error, Brier score, negative log likelihood, entropy-error correlation, risk-coverage, selective Dice, area under the risk-coverage curve;
- systems: latency percentiles, frames per second, peak memory, parameter/checkpoint size, action distribution, full inference avoided, and accuracy retained relative to always-full;
- robustness: degradation from clean results across controlled corruptions and configured severity levels.

Metric interpretation must include case counts, confidence intervals, threshold, spacing assumptions, empty-mask convention, validity coverage, hardware, and data provenance. The repository contains no fabricated performance numbers.

## Known failure modes

- Blank, extremely dark, saturated, missing-band, or dropped slices may cause abstention.
- Motion beyond the registration limit causes propagation rejection and full inference.
- Rotation, nonrigid deformation, probe pressure, out-of-plane motion, and topology change can invalidate translation-only propagation.
- Incorrect slice axis, affine, intensity scale, label mapping, or image/mask alignment can invalidate all downstream results.
- Thin, small, low-contrast, disconnected, or rapidly appearing targets may be lost during thresholding, propagation, or refinement.
- Unseen speckle, shadow, scanner processing, anatomy, or acquisition protocols can produce confident errors.
- Rule thresholds can oscillate or choose inefficient actions when calibration shifts.
- A missing refiner changes controller execution by falling back to full inference.
- A centered 2.5D window uses future slices and is not strictly causal for live acquisition.
- Empty valid masks and abstained masks have different meanings; collapsing them biases metrics.

## Bias and generalization limitations

The synthetic generator has no meaningful demographic representation and cannot reveal patient-group bias. Real ultrasound appearance varies with anatomy, pathology, body habitus, age, operator technique, probe, scanner, presets, site, and annotation practice. Patient-level splitting limits direct leakage but does not ensure independence across sites or devices. Robustness corruptions approximate only selected perturbations.

Before any consequential research conclusion, evaluate prospectively defined subgroups, external sites/devices, inter-rater variation, failure and abstention rates, calibration, and distribution shift. Report missingness and coverage alongside accuracy; selective metrics can hide disproportionate abstention.

## Hardware and resource assumptions

The code supports Python 3.11/3.12 on CPU, CUDA when installed and enabled, and Apple MPS when available and enabled. No GPU, cloud service, paid API, network, or ultrasound hardware is required. Defaults target no more than 8 GiB RAM and warn at 35 GiB generated storage, 20 GiB projected preprocessing, and 500 MiB per checkpoint. Actual latency and memory are host-specific.

## Reproducibility

Each YAML profile defines the root seed, data dimensions/splits, preprocessing, model, optimizer, streaming, corruption, quality, controller, evaluation, and application settings. Seeding covers Python, NumPy, PyTorch, accelerators, and DataLoader workers. Training checkpoints retain model/optimizer/scheduler/scaler state, epoch, best metric, model type, class mapping, configuration, and seed. CSV/JSON artifacts avoid mandatory external trackers.

For a reproducible result, retain:

1. exact source version or commit;
2. Python and dependency environment;
3. configuration and random seed;
4. input manifest and immutable data fingerprints;
5. checkpoint hashes and run summaries;
6. device and host details;
7. complete evaluation directory.

Determinism can still vary across hardware backends and library versions. Re-run equivalence checks after upgrades.

## Versioning and changes

The package follows semantic-version-style releases while at 0.x prototype status. Architecture, preprocessing, label mapping, controller thresholds, or metric-convention changes can alter results and should be treated as model-version changes. A deployed research checkpoint must never be identified only as `best.pt`; pair it with its run directory, source version, configuration, and checksum.

## Ethical and clinical disclaimer

This software is provided for research demonstration only, without warranty. It has not undergone clinical validation, quality-system development, safety assurance, or regulatory review. Users are responsible for lawful data access, privacy, governance, security, study design, statistical interpretation, and human oversight. Do not use outputs for clinical decisions.
