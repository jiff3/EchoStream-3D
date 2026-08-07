# Dataset Guide

EchoStream-3D supports locally generated demonstration volumes and user-provided paired image/label volumes. It never requires a network download and does not automatically download any dataset, especially one larger than 10 GB.

## Required NIfTI directory format

The scanner-independent convention is one directory per case:

```text
data/raw/
|-- case_0001/
|   |-- image.nii.gz
|   `-- label.nii.gz
|-- case_0002/
|   |-- image.nii.gz
|   `-- label.nii.gz
`-- case_0003/
    |-- image.nii.gz
    `-- label.nii.gz
```

Uncompressed `.nii`, compressed `.npz`, and `.npy` inputs are also accepted by the ingestion API. For `.npz`, image keys may be `image`, `volume`, or `arr_0`; label keys may be `label`, `mask`, `target`, or `arr_0`. Compressed NIfTI is recommended for interoperable raw storage.

Each image and label must:

- be three-dimensional;
- have exactly matching shapes;
- contain finite label values;
- use integer, non-negative labels representable as `uint8`;
- contain at least one foreground voxel when labels are required.

Image nonfinite values are rejected at manifest validation and are replaced safely if encountered during direct preprocessing. The default task uses label `0` for background and nonzero foreground. Binary segmentation is the validated end-to-end path; multiclass model outputs and losses are available, but a new label mapping and downstream validation are required for a multiclass study.

The default raw `slice_axis` is `2`, matching many NIfTI arrays shaped as `(X, Y, Z)`. Set `slice_axis` explicitly in a manifest when the acquisition order is stored on another axis. Processed arrays are canonical `(depth, height, width)`.

## Manifest format

The required CSV columns are:

```csv
case_id,image_path,label_path,split
case_0001,/data/raw/case_0001/image.nii.gz,/data/raw/case_0001/label.nii.gz,train
case_0002,/data/raw/case_0002/image.nii.gz,/data/raw/case_0002/label.nii.gz,
```

Optional columns are:

- `patient_id`: grouping identifier used to prevent patient leakage. It defaults to `case_id`.
- `slice_axis`: acquisition/slice dimension in the raw volume. It defaults to `2`.

Paths may be absolute or relative to the manifest directory. `split` must be empty, `train`, `validation`, or `test`. A case ID must appear only once. A patient ID may cover multiple cases, but every case for that patient must remain in one partition.

Create and validate a manifest by scanning the directory:

```bash
python -m echostream.cli.create_manifest --config configs/demo.yaml --raw-dir data/raw
```

Validate and finalize an existing CSV instead:

```bash
python -m echostream.cli.create_manifest --config configs/demo.yaml --input-manifest path/to/input.csv --output data/manifests/cases.csv
```

Use `--labels-optional` only for inference-only manifests. Training and labelled evaluation still require references.

## Patient-level splitting

Default split fractions are 70% train, 15% validation, and 15% test. Assignment is deterministic for the configured seed and groups by `patient_id`, never by slice. Existing explicit splits are preserved. Unassigned patients are allocated while respecting existing assignments; conflicting assignments for one patient are rejected. For very small smoke datasets, the splitter places at least one patient in each partition when three or more independent patient groups make that possible.

The finalized manifest is accompanied by split metadata recording the seed, requested fractions, patient count, and case counts. This metadata is part of the reproducibility record. A split is not a substitute for checking that separate identifiers do not represent repeated acquisitions from the same person.

## Synthetic demonstration data

Generate the local dataset with:

```bash
python -m echostream.cli.make_demo_data --config configs/demo.yaml --output data/raw
```

The seeded NumPy/SciPy generator creates a smooth anatomical background, one to three irregular ellipsoidal foregrounds, correlated texture, multiplicative speckle, depth attenuation, random gain, mild blur, optional acoustic shadows, optional dropout, and slight slice-to-slice motion. It writes a matching binary mask. Demo cases use 128 x 128 slices and depths from 32 to 48; smoke cases use 64 x 64 slices and depths from 16 to 20 under the current smoke profile.

Synthetic volumes exist to exercise code paths, invariants, exports, training loops, controller branches, and evaluation plumbing without distributing patient data. They are not clinical ultrasound, a digital phantom validated against a scanner, or evidence of clinical accuracy, calibration, robustness, or generalization. Results on these cases must always be labelled as demonstration results.

## Adapting a public or private dataset

1. Obtain the dataset directly from its authorized provider under its original terms and license.
2. Confirm that research use, derivative masks, and local conversion are permitted.
3. De-identify files and headers according to the applicable governance protocol.
4. Convert each image and label to aligned three-dimensional NIfTI volumes.
5. Choose stable, non-identifying `case_id` and patient-group `patient_id` values.
6. Record the slice axis and verify physical orientation visually; the code does not infer acquisition chronology from anatomy.
7. Map labels deliberately, preserving a written class mapping.
8. Run manifest validation before preprocessing.
9. Inspect processed slices and masks for alignment, interpolation errors, and accidental axis reversal.
10. Treat thresholds, preprocessing ranges, and corruption severities as dataset-specific research parameters.

EchoStream-3D does not scrape, mirror, or silently fetch public datasets. Users must obtain real datasets under their original access conditions, terms, and licenses. The repository's MIT license applies to source code only and does not grant data rights.

## Preprocessing and metadata

```bash
python -m echostream.cli.preprocess --config configs/demo.yaml
```

Each case is handled sequentially. Images become `float32` for normalization, are percentile-clipped (0.5 and 99.5 by default), scaled to `[0, 1]`, resized slice-by-slice, and stored as `float16` when configured. Masks use nearest-neighbor interpolation and are stored as `uint8`. Depth is preserved unless `maximum_depth` requests a centered crop.

The compressed output `data/processed/<case_id>.npz` contains:

- `image`: canonical `(D, H, W)` intensities;
- `mask`: canonical `(D, H, W)` labels;
- `metadata`: JSON containing case/patient/split, original and processed shapes, spacing, affine, slice axis, normalization parameters, dtype, and a source fingerprint;
- `affine`: a 4 x 4 array when source geometry exists.

An unchanged source fingerprint reuses the existing archive when overwrite is disabled. The dataset loader opens cases on demand and keeps only a small configurable LRU cache; it does not preload all volumes by default.

## Storage recommendations

- Keep raw input read-only and back it up separately from reproducible generated artifacts.
- Prefer compressed `.nii.gz` for raw interoperability and compressed `.npz` for processed arrays.
- Keep `data/raw`, `data/processed`, and `artifacts` out of Git; repository rules already ignore generated content.
- Use mounted directories in Docker rather than copying data into an image.
- Run `echostream-resource-audit --config <profile>` before expanding case count or resolution.
- Preprocessing warns when estimated output exceeds 20 GiB; the resource audit warns when configured raw, processed, and artifact storage exceeds 35 GiB.
- Delete or archive superseded run directories deliberately. Do not remove the only copy of source data or results without a retention decision.

The estimate uses processed voxel count and configured dtypes, so compression ratios and filesystem overhead can differ from the projection.

## Privacy and governance

Ultrasound images and NIfTI metadata can contain protected or identifying information. Before placing real cases in this layout:

- use an approved de-identification process, including metadata review;
- do not encode names, medical-record numbers, dates of birth, or other identifiers in paths or case IDs;
- restrict filesystem and backup access according to institutional policy;
- document consent, legal basis, purpose, retention, deletion, and incident procedures;
- review whether derived masks and exported dashboard reports inherit the source data's sensitivity;
- never commit data, access tokens, credentials, or private manifests to the repository.

The software does not provide compliance, anonymization, secure transfer, or access-control guarantees. Those responsibilities remain with the data controller and research institution.
