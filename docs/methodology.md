# Methodology

EchoStream-3D is an experimental framework for studying accuracy, reliability, and compute trade-offs in an ordered ultrasound slice stream. It does not encode or claim a preferred operating point. Every reported value is calculated from a supplied dataset, checkpoint set, configuration, and hardware run.

## Problem formulation

For a processed volume `I` with depth `D`, frame `z` contains a centered odd slice window. With the default width five, the channels are `I[z-2]` through `I[z+2]`; reflection or edge padding supplies out-of-range channels. The target is the mask at `z`. A streaming session produces a probability volume `P`, binary mask `M`, and separate validity volume `V`. An abstention sets `V[z] = false`; it is not converted to an all-background prediction.

## Independent 2D baseline

The `unet2d` system receives only the center slice with shape `[B, 1, H, W]`. It uses the same compact four-level U-Net family as the 2.5D model so that the main architectural difference is adjacent-slice context. During evaluation, `2d_independent` executes this model independently on every frame, with no propagation or controller.

## 2.5D segmentation

The `unet25d` system treats adjacent slices as input channels and returns logits for only the center slice. The default channel progression is approximately 16, 32, 64, and 128, with a bottleneck capped at 256. Blocks use Kaiming-initialized convolutions, group normalization, SiLU activation, spatial dropout, bilinear upsampling, and skip connections. The demo configuration enforces fewer than five million trainable parameters.

For binary segmentation, training minimizes an equal-weight combination of binary cross-entropy with logits and soft Dice loss. For multiclass output, cross-entropy is combined with multiclass soft Dice. Smoothing makes empty-target cases finite. AdamW, optional cosine scheduling, gradient clipping, validation each epoch, early stopping, and best-by-validation-Dice checkpointing form the training protocol.

The `25d_always_full` evaluation system executes the 2.5D checkpoint at every slice and acts as the accuracy and latency reference. It is not presumed to be clinically accurate.

## Mask propagation

`PhaseCorrelationPropagator` estimates translation between the previous and current observed center slices using phase cross-correlation. A SciPy bilinear shift then moves the previous probability map into the current coordinates with constant boundary fill, never wraparound. Probabilities are clipped to `[0, 1]`.

Propagation is invalid when either image is nearly uniform, estimation is nonfinite, translation exceeds the configured maximum, or registration error exceeds its limit. Invalid registration cannot lead to `reuse`; it forces full inference unless image quality has already caused abstention.

The translation-only model is inexpensive and interpretable, but it cannot represent rotation, scale, probe pressure, tissue deformation, out-of-plane motion, or topology change.

## Refinement network

`MaskRefiner` receives two channels: the current center image and the propagated probability. Three to five small residual convolution blocks with group normalization predict a logit correction relative to the propagated probability. Configuration enforces fewer than 250,000 trainable parameters.

Refinement training derives imperfect inputs from training masks with seeded combinations of translation, dilation, erosion, boundary noise, holes, component removal, false-positive blobs, Gaussian smoothing, and probability noise. The unmodified center mask remains the target. This synthetic perturbation process trains correction behavior without pretending to reproduce every registration failure.

## Input-quality assessment

`ImageQualityAssessor` deterministically measures each observed center slice using inexpensive image statistics:

- intensity standard deviation and percentile contrast;
- mean gradient magnitude and edge density;
- dark- and saturated-pixel fractions;
- near-constant-region fraction;
- change from the previous observed slice;
- missing-row and missing-column fraction;
- an optional speckle estimate.

Configured scales and penalties convert the measurements to a bounded quality score. Individual values remain attached to the result so an interface can explain an unreliable frame. This score is a heuristic for software research, not an image-quality standard or diagnosis.

## Predictive uncertainty

For binary probability `p`, normalized pixel entropy is:

```text
H(p) = -[p log(p) + (1-p) log(1-p)] / log(2)
```

The framework reports the entropy map, mean full-image entropy, mean foreground entropy, high-entropy-pixel fraction, and confidence margin. Deterministic single-pass inference is the default real-time path. Optional Monte Carlo dropout adds predictive variance and deterministic-versus-MC disagreement, with its additional latency measured rather than hidden.

Uncertainty values describe the model's output distribution. They are not guaranteed to be calibrated, causal explanations, or estimates of clinical risk.

## Temporal measurements

Per-frame controller inputs include probability-map disagreement with propagation, thresholded-mask disagreement, foreground-area change, centroid displacement, boundary change, sudden foreground appearance/disappearance, and steps since the last full inference. Research evaluation additionally calculates consecutive probability and binary differences, volume variation, centroid displacement, mask flicker, invalid-frame rate, sudden changes, and temporal consistency conditioned on reference-mask change.

Conditioning on ground-truth change helps distinguish prediction instability from genuine anatomical change in labelled data. It is used only for evaluation, never as model or controller input.

## Adaptive decision rules

The default controller applies rules in this exact priority order:

1. Abstain below the quality threshold.
2. Run full inference if no previous prediction exists.
3. Run full inference after invalid registration.
4. Run full inference at the maximum interval since the previous full action.
5. Run full inference above the full change threshold.
6. Run full inference above the full entropy threshold.
7. Run full inference above the full temporal-disagreement threshold.
8. Refine above the refine change threshold.
9. Refine above the refine entropy threshold.
10. Otherwise reuse the valid propagated probability.

Every threshold comes from YAML. The result includes the action, stable reason code, explanation, all comparisons, and a decision-confidence value. If no refinement checkpoint is available, a would-be `refine` action falls back to `full` with an explicit reason. A caller may force full inference or clear prior state.

## Abstention semantics

Abstention means the system did not produce a valid segmentation for the frame. The engine writes NaN probability at that slice and leaves the validity volume false. Aggregate segmentation metrics operate on valid predictions or report selective behavior explicitly. Interfaces display: "Prediction unreliable - reacquisition or manual review recommended." This is a research workflow warning, not a medical decision.

## Compared systems

Evaluation uses four fixed system definitions:

- `2d_independent`: one-channel model on every center slice.
- `25d_always_full`: five-channel model on every slice.
- `25d_propagate_reuse`: 2.5D initialization with full/reuse decisions and refinement disabled.
- `echostream_adaptive`: full, refine, reuse, and abstain enabled.

This naming prevents controller behavior from being conflated with the underlying segmentation checkpoint.

## Segmentation, surface, and statistical reporting

Evaluation computes Dice, IoU, precision, recall, specificity, pixel accuracy, foreground-area error, 95th-percentile Hausdorff distance, average symmetric surface distance, and surface Dice at a configurable tolerance. Empty/empty masks receive the perfect-overlap convention; one-empty surface comparisons receive a finite worst-case diagonal distance so aggregate CSV and JSON values remain finite.

Outputs retain per-frame and per-case rows. Aggregates include mean, standard deviation, median, interquartile range, and seeded bootstrap 95% confidence intervals when configured. Smoke mode uses a low bootstrap count to remain fast. None of these statistics compensate for an unrepresentative dataset.

## Reliability analysis

Expected calibration error bins confidence against correctness. Brier score and negative log likelihood assess probabilistic error. Entropy-error correlation tests whether uncertainty rises with mistakes. Risk-coverage and selective-Dice curves rank frames by confidence as low-confidence frames are rejected; area under the risk-coverage curve summarizes this trade-off. Validity and abstention are preserved rather than encoded as zero-valued predictions.

## Robustness testing

The evaluator applies controlled categories independently: speckle, blur, gain shift, translation, acoustic shadow, partial dropout, entire-slice dropout, and mixed corruption. Mild, moderate, and severe settings are configured numerical levels, not claims of clinical severity. Performance degradation is calculated relative to the same system's clean-input result. Fixed seeds make the corruption sequence repeatable.

These corruptions probe expected software behavior and controller branches. They do not exhaust scanner artifacts, anatomy-dependent failure, adversarial input, acquisition drift, or real-world distribution shift.

## Latency and resource benchmarking

Models are loaded before measurement and warmed up for a configurable number of iterations. Streaming measurements use batch size one and `time.perf_counter_ns` around quality, propagation, controller, segmentation, refinement, uncertainty, and total processing components. Reports include mean, median, p90, p95, and p99 latency, frames per second, peak resident memory, parameter count, checkpoint size, action percentages, full inferences avoided, and accuracy retained relative to always-full inference.

Loading and preprocessing time are excluded from per-frame model latency. Timing is specific to the machine, process state, device backend, thread configuration, and input size; results from different hosts are not directly comparable without a controlled protocol.

## Controller threshold sweep

The sweep varies full/refine change thresholds, full/refine entropy thresholds, maximum steps between full inference, and the abstention-quality threshold. Candidate full, propagation, and refinement outputs are cached for clean frames and controller configurations are replayed without retraining. Because temporal policies are stateful, the cache strategy and anchoring assumptions are recorded in the evaluation summary.

Each row reports mean Dice, p95 latency, full-inference rate, abstention rate, peak memory, and the complete threshold configuration. Pareto efficiency is identified programmatically by maximizing Dice while minimizing latency/full-inference/abstention costs. The code does not label a configuration "best" without an explicit objective or measured support.

## Limitation of treating a volume as a stream

A retrospective 3D volume supplies a clean, indexed slice order and, for a centered window, future neighbors. A real acquisition can have irregular timing, dropped frames, reversals, variable spacing, probe motion, online-only context, and operator decisions that depend on live feedback. Consequently:

- the default five-slice window is not strictly causal because it includes `z+1` and `z+2`;
- volume index is only a timestamp proxy;
- adjacent stored slices may not represent smooth temporal motion;
- a 2D translation registration model does not recover 3D physical motion;
- retrospective labels can create an evaluation setting unavailable online;
- measured simulator latency omits scanner transport, decoding, and integration overhead.

EchoStream-3D should therefore be understood as a reproducible slice-stream simulation framework. Live prospective use would require a causal window design, hardware integration, protocol-specific validation, safety engineering, and appropriate regulatory and ethical review.
