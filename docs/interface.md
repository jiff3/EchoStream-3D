# Streamlit research interface

Run the dashboard locally from the repository root:

```bash
streamlit run app/streamlit_app.py
```

The default configuration is `configs/demo.yaml`. A different file can be supplied
with Streamlit's application-argument separator:

```bash
streamlit run app/streamlit_app.py -- --config configs/smoke.yaml
```

## Workflow

Choose a processed-data directory and case, then select a trained 2.5D segmentation
checkpoint. The refiner is optional; without it, controller requests for refinement
are explicitly converted to full inference by the streaming engine. Device choices
are validated against local CUDA or Apple MPS availability, with CPU always
supported.

The stream interval is inclusive and may run forward or reverse. Next processes one
new frame only after the viewed history reaches the frontier. Previous navigates
already processed results. Jump processes any intervening acquisition frames in
order. Auto-play advances one frame per finite rerun and stops at the selected end.
Reset clears prediction history and all reconstructed volumes. Force full runs the
next unprocessed frame through the complete segmenter.

The image panels use a consistent top-left origin. Green indicates predicted or
true-positive foreground, red false positive, and blue false negative. Reference
masks are displayed for evaluation only and are never supplied as model input.
Abstained frames show no segmentation and carry the warning “Prediction unreliable
— reacquisition or manual review recommended.” This is an input-reliability warning,
not a diagnosis or clinical decision.

## Mock and synthetic data labeling

Real inference cannot start without a valid segmentation checkpoint. The optional
deterministic mock mode exists only to validate interface behavior. It is labeled as
not being model output in the page and exported report. Cases matching the local
generator's processed provenance display a separate procedurally generated
demonstration-data notice.

## Resource controls and downloads

Model resources and case metadata are cached across reruns. The 3D view is hidden by
default. When enabled, it uses only valid processed slices, max-pools large masks,
and caps the generated face count. Empty masks do not invoke marching cubes.

Downloads contain frame-level CSV, session-summary JSON, predicted-mask and
validity-mask compressed NIfTI, compressed probability NPZ, and a Markdown report.
The report records configuration, checkpoint or mock provenance, case and stream
settings, aggregate accuracy/latency/action metrics, quality warnings, and the
research-only disclaimer.
