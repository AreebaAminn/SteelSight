# SteelSight project plan

## Architecture assumptions

- The initial input is a still image of a steel surface. Confirm which defect classes, image resolutions, and imaging conditions the selected dataset covers.
- The available annotations determine the first prediction contract. Use image-level labels for classification, bounding boxes for detection, or pixel masks for segmentation. Confirm how defect-free images and missing annotations are represented and record how mixed label types will be handled before fixing an output schema.
- Keep ingestion and validation, preprocessing, modeling, training, and inference as separate responsibilities inside `steelsight`. The detection smoke step reuses Pillow for validated image loading, emits RGB `float32` tensors in channel-first order, and delegates normalization and resizing to TorchVision. OpenCV is planned for further preprocessing. When localizing defects, track spatial transforms so predictions can be mapped back to the original image.
- Where available, split by a shared source identifier such as coil, strip, or production batch. The local NEU-DET XML identifies the source database. The implemented 70/15/15 split balances image-level category counts and groups exact decoded-pixel matches. Review overlapping crops before freezing splits for evaluation.
- Use small CPU-based fixtures for unit tests. The baseline uses COCO-pretrained Faster R-CNN MobileNetV3-Large 320 FPN with a seven-class predictor, batch size one by default, and one trainable MobileNet stage. A bounded CUDA dry run checks the pipeline before full training.
- Report COCO bounding-box mAP at IoU 0.50 and at IoUs 0.50 through 0.95. Select checkpoints on validation mAP@0.5:0.95 and reserve the test split for final evaluation.
- For validation error analysis, report per-class AP at IoU 0.50, IoU 0.75, and across 0.50 through 0.95. Review representative detections and sweep confidence cutoffs for class-aware F1, localization errors, duplicates, class confusion, and missed defects. Freeze the selected operating point before final test evaluation.
- The backbone experiment compares one and two trainable MobileNet feature stages with the same initialization, training settings, manifest, and detector postprocessing. Use validation AP@0.75 and class-level AP to assess localization alongside epoch time and peak CUDA memory.

## Milestones

| Milestone | Deliverables and completion criteria |
| --- | --- |
| 1. Project scaffold | Document objectives, assumptions, coding guidelines, and data storage. Verify the package builds and the smoke test passes. |
| 2. Dataset and task definition | Select a dataset and review its license, labels, coverage, and source identifiers. Document the prediction contract and representative limitations. |
| 3. Data pipeline | Implement and test image and annotation validation, preprocessing, and split generation. Record the split membership for a versioned snapshot and define the evaluation protocol, including metrics, before baseline development. |
| 4. PyTorch baseline | Implement a baseline suited to the labels. Record the code revision, dataset and split versions, resolved dependencies, configuration, seeds, and hardware. Keep checkpoints and logs in local artifact storage. |
| 5. Evaluation and inference | Use the validation split for model selection and the held-out test split for final reporting. Document representative failure cases and provide a reproducible command for single-image and folder inference. |
| 6. Portfolio release | Publish setup and reproduction instructions, inspection examples, and known limits. Confirm the licenses permit redistribution of any examples or artifacts included in the release. |
| 7. Backbone ablation | Reproduce the saved one-stage validation scores and verify both stage settings with paired CUDA dry runs. Run the two-stage experiment explicitly, then compare the selected checkpoints on the fixed validation split for overall and per-class AP, epoch time, and peak GPU memory. |
| 8. Extended training | Restore Experiment B at epoch 10 and verify the reduced learning rate with a bounded run. Train the extension explicitly through epoch 20, then compare overall and per-class validation AP with Experiment B, focusing on crazing AP@0.75. |
| 9. Input-resolution ablation | Verify the 320- and 640-pixel transforms and finish paired bounded CUDA runs. Start both full arms from the same epoch-19 two-stage checkpoint and train through epoch 24. Compare validation AP, with an emphasis on AP@0.75 for crazing and rolled-in scale, alongside memory, speed, latency, and model size. |
| 10. Research report and YOLO26n baseline | Consolidate the verified Faster R-CNN checkpoint results. Add an isolated, pinned YOLO26n workflow using the frozen split, test train/validation-only conversion, and verify 320-pixel training and common COCO scoring on bounded GPU subsets. Start full YOLO training explicitly and compare both families on the 270 validation images. |
| 10B. YOLO confidence diagnostic | Re-score the saved 320-pixel YOLO26n checkpoint across four cutoffs on the fixed validation split. Verify native validation filtering, class and box conversion, preprocessing, and the training duplicate. Document the training curves and a reproducible 40-epoch follow-up. |
| 11. YOLO cosine-40 fine-tuning | Add the opt-in cosine and grayscale augmentation recipe from the original COCO-pretrained weights. Verify warmup, checkpoint selection, and common COCO comparison with a bounded CUDA run. Start the 40-epoch experiment explicitly and compare both YOLO checkpoints at confidence 0.001 and Faster R-CNN references on the same validation images. |
