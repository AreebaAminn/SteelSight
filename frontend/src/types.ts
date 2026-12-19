export interface ModelIdentity {
  name: string;
  architecture: string;
  epoch: number;
  checkpoint_sha256: string;
}

export interface DefectClass {
  class_id: number;
  class_name: string;
}

export interface Detection extends DefectClass {
  confidence: number;
  bbox_xyxy: [number, number, number, number];
}

export interface ClassCount extends DefectClass {
  count: number;
}

export interface Health {
  status: "ready" | "unavailable";
  device: "cuda" | "cpu" | null;
  message: string | null;
}

export interface ModelInfo {
  model: ModelIdentity;
  classes: DefectClass[];
  input_resolution: number;
  native_score_floor: number;
  native_nms_iou: number;
  detection_cap: number;
  confidence_threshold: number;
  evaluation: {
    dataset: string;
    test_images: number;
    ap50: number;
    ap75: number;
    map50_95: number;
    confidence_threshold: number;
    match_iou: number;
    precision: number;
    recall: number;
  };
  upload_limits: { max_bytes: number; max_pixels: number; max_side: number };
  limits: string[];
}

export interface PredictionResponse {
  width: number;
  height: number;
  model: ModelIdentity;
  confidence_threshold: number;
  detections: Detection[];
  class_counts: ClassCount[];
  detection_count: number;
  inference_ms: number;
  preview_png_base64: string;
}
