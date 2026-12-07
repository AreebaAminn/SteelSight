# Dataset organization

Create directories as datasets are added. Use a dataset name and version in each local path so experiments can refer to a specific snapshot.

| Path | Contents |
| --- | --- |
| `data/raw/<dataset>/<version>/` | Original images, annotations, and upstream metadata. Keep each version immutable. |
| `data/interim/<dataset>/<version>/` | Regenerable conversion outputs, validation reports, or temporary preprocessing results. |
| `data/processed/<dataset>/<version>/` | Validated records and split manifests consumed by training and evaluation. Use separate outputs for different preprocessing or split configurations. |

Record each dataset’s source, upstream release or checksum, license, annotation schema, class mapping, and grouping identifiers where available. Reference images and annotations by stable IDs or relative paths. Record the source version, code revision, and configuration used to produce each derived version. Keep split membership with the versioned data and reference it from experiment records.

Git tracks this guide. Dataset files, derived data, and local manifests stay in dataset storage. Use `artifacts/` or configured external storage for run outputs such as checkpoints, predictions, and reports.
