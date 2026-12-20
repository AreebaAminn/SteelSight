# Dataset organization

Create directories as datasets are added. Use a dataset name and version in each local path so experiments can refer to a specific snapshot.

| Path | Contents |
| --- | --- |
| `data/raw/<dataset>/<version>/` | Original images, annotations, and upstream metadata. Keep each version immutable. |
| `data/interim/<dataset>/<version>/` | Regenerable conversion outputs, validation reports, or temporary preprocessing results. |
| `data/processed/<dataset>/<version>/` | Validated records and split manifests consumed by training and evaluation. Use separate outputs for different preprocessing or split configurations. |

The explorer reads the local NEU-DET snapshot from `data/raw/NEU-DET/`. It pairs JPEGs in `IMAGES/` with Pascal VOC XML files in `ANNOTATIONS/` by filename stem. The dataset uses both full filenames and stems in its XML `<filename>` fields.

The NEU-DET split command writes `data/processed/NEU-DET/splits/seed-42.json`. The manifest lists the image filenames for each split alongside the seed and split percentages. Use `IMAGES/<filename>` and `ANNOTATIONS/<stem>.xml` relative to the same raw snapshot when consuming it.

The baseline reads the existing train and validation lists and records the manifest SHA-256 in the checkpoint. Resumption checks the original hash before starting another epoch. Detailed validation and checkpoint comparison check the saved hash and use the validation list. Reserve test images and annotations for final evaluation.

The 320- and 640-pixel experiment reads the same image and annotation pairs from the fixed split. TorchVision resizes images and training boxes in memory and returns predictions in original image coordinates. The configured resolution belongs to the model checkpoint metadata.

The YOLO26n workflow checks the original manifest checksum and all 1,800 filename entries. It creates independent JPEG copies and one normalized text label file per image for `train` and `val` under the run’s `dataset/`. It reuses validated XYXY pixel-edge coordinates and subtracts one from SteelSight’s foreground IDs to produce YOLO IDs 0–5 in the same order. `export.json` records the original split counts and the exported filenames. The test entries remain in the original manifest as a holdout and no test paths enter the derived `dataset.yaml`.

The YOLO26n diagnostic found one exact repeated `patches` label in the training image `patches_198.jpg` and zero exact repeated rows in validation. The XML and exported text file retain both occurrences. Ultralytics 8.4.231 kept one occurrence in its training cache. The [diagnostic report](../docs/experiments/neudet-yolo26n-diagnostic.md) records the coordinates and the validation conversion audit.

The cosine-40 recipe uses the same checksummed manifest and label export. Its training augmentations operate in memory on decoded images and box coordinates. Common COCO comparisons use the original validation JPEGs and XML-derived boxes for both YOLO runs and the Faster R-CNN references.

The independent final-evaluation loader is separate from the training and validation loader. It requires explicit final-test authorization, selects only `splits.test` and shares the existing RGB and Pascal VOC conversion. The dedicated evaluator checks the frozen manifest and checkpoint hashes before creating this loader. Final reports and any test-image overlays belong in Git-ignored `artifacts/` storage. See the [held-out evaluation protocol](../docs/research/milestone-19-evaluation-protocol.md).

Record each dataset’s source, upstream release or checksum, license, annotation schema, class mapping, and grouping identifiers where available. Reference images and annotations by stable IDs or relative paths. Record the source version, code revision, and configuration used to produce each derived version. Keep split membership with the versioned data and reference it from experiment records.

Git tracks this guide. Dataset files, derived data, and local manifests stay in dataset storage. Use `artifacts/` or configured external storage for run outputs such as checkpoints, predictions, and reports.

The web inspection application checks the frozen manifest and checkpoint hashes for provenance. It does not open dataset images or annotations. User-provided JPEG and PNG images are decoded and inspected in memory, with optional downloads generated in the user's browser. Uploads are never added to the NEU-DET dataset or its manifests.

For container deployment, provision the original checksum-matching manifest and selected checkpoint through private, read-only mounts. The Docker build context excludes the dataset, manifests, checkpoint files and experiment outputs. The [dataset authors' page](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm) provides downloads and citation information, but the available provenance does not establish redistribution or public inference rights for this snapshot and checkpoint. Keep these artifacts and dataset-derived visualizations private pending explicit permission. Use original or explicitly licensed uploads for demonstration, and see the [deployment guide](../docs/deployment.md) for release gates.
