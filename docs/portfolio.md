# SteelSight · Computer vision research and inspection portfolio

SteelSight explores reproducible object detection for hot-rolled steel surface inspection. It connects dataset validation, controlled model experiments, independent evaluation and an interactive full-stack application. The goal is to help an engineer review possible surface defects and their locations.

## Dataset and problem

NEU-DET contains 1,800 annotated grayscale steel surface images at 200 × 200 pixels across crazing, inclusion, patches, pitted surface, rolled-in scale and scratches. SteelSight validates the Pascal VOC annotations and converts them to zero-based XYXY coordinates. The fixed seed-42 split reserves 1,260 images for training, 270 for validation and 270 for independent held-out evaluation. [Dataset authors](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm) · [Data guide](../data/README.md)

The model outputs labeled bounding boxes and confidence scores. Fine, irregular surface defects are difficult to localize tightly, especially crazing. Limited image variety, lighting, scale and domain shift affect generalization.

## Experimental research journey

| Experiment on the same validation split | Strict COCO mAP50:95 | Finding |
| --- | ---: | --- |
| Faster R-CNN MobileNetV3, one stage | 0.261956 | First reproducible baseline |
| Two trainable backbone stages | 0.315655 | Greater trainable capacity improved overall AP |
| Extended training, epoch 19 | 0.334842 | Additional training improved strict AP |
| Paired input resolution 320 / 640 | 0.334225 / 0.339142 | Small strict AP improvement at 640, with weaker tight crazing and rolled-in scale AP |
| ROI box regression weight 1 / 2 | 0.353211 / 0.357939 | Controlled localization experiment |
| Crazing classification weight 1 / 1.5 | 0.364383 / 0.363160 | Selected control had highest strict validation AP |

The research also tested YOLO26n, focal loss and targeted hard-negative learning, and audited RPN proposal recall, ROI confidence/localization, NMS and matched-recall false positives. YOLO and Faster R-CNN were scored using the shared COCO evaluator on the same validation annotations with documented native postprocessing differences. The matched-recall experiment showed why a lower false-positive count at a fixed score threshold can accompany lost recall. The single-seed differences between the leading controls were small. [Experiment report](experiments/neudet-faster-rcnn.md) · [Matched recall](research/milestone-17-results.md) · [Selection evidence](research/milestone-18-results.md)

## Selected model and independent evaluation

The frozen epoch-33 Faster R-CNN MobileNetV3-Large FPN has two trainable backbone stages in its training lineage, a seven-class predictor (background plus six defects), and a 640-pixel input transform. Selection prioritized strict validation AP, tight localization, crazing behavior, false positives and reproducibility. The accepted confidence cutoff is 0.30 after native detection postprocessing.

| Independent NEU-DET test metric | Value |
| --- | ---: |
| AP50 | 0.733572 |
| AP75 | 0.335210 |
| mAP50:95 | **0.371378** |
| Precision at score 0.30, IoU 0.50 | 54.94% |
| Recall at score 0.30, IoU 0.50 | 78.20% |

These results refer to the 270 held-out images and 633 annotations evaluated after model selection and configuration freeze. AP uses all native outputs, and the fixed operating point is reported separately. Crazing AP75 was just 0.039510 with 15 of 112 objects matched at IoU 0.75 at confidence 0.30. [Independent test report](research/milestone-19-results.md) · [Model card](model-card.md)

## Application and demonstration

The browser dashboard uses React, TypeScript, Vite and Tailwind CSS. FastAPI verifies the checkpoint and manifest hashes once at startup, validates the uploaded image, performs FP32 TorchVision inference and returns original-coordinate predictions. The UI displays class-specific boxes and counts, exports the annotated PNG and JSON, and shows verified test metrics and research limitations. Uploads remain in memory. The backend uses a single admission slot, rate and timeout controls, explicit host/CORS configuration and safe errors.

For a live local demonstration, start the application using the [deployment guide](deployment.md). Upload an original or explicitly licensed image resembling the dataset domain and run inspection. Toggle bounding boxes, inspect scores and export the current prediction. The research/about view presents the independent evaluation and the frozen settings. A zero result correctly means no detection reached the configured score threshold; use the native-score diagnostic to investigate. Demonstration inputs have no benchmark ground truth and their output is not an independent performance measurement.

The application is prepared for a separate static frontend and non-root CPU inference container, with CUDA available locally. The CPU benchmark observed median application times of 174 ms for 200 × 200 synthetic inputs and 1,199 ms for 8-MP inputs on the development laptop. Deployment resource needs, dependency review and remaining licensing gates are documented in the [deployment guide](deployment.md).

## Limitations and future research

- NEU-DET represents a narrow image distribution. Real-world production performance, defect-free images, larger field-of-view images and confidence calibration require further independent work.
- Tight localization of irregular crazing remains a significant limitation. Future research could investigate texture-oriented supervision, more representative annotated data and localization error analysis without retuning the frozen release using its held-out test set.
- The local demonstration supports human inspection only. It has no industrial certification or validated physical defect dimensions. A public release requires artifact rights, container qualification, and gateway/security review. Model weights and NEU-DET examples are intentionally private pending that review.
