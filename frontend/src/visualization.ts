import type { CSSProperties } from "react";
import type { Detection, PredictionResponse } from "./types";

const colors: Record<number, string> = {
  1: "#facc66",
  2: "#56d2ef",
  3: "#a6e879",
  4: "#ff899d",
  5: "#c7a6ff",
  6: "#f5a35e",
};

export const classColor = (id: number): string => colors[id] ?? "#ffffff";
export const classLabel = (name: string): string => name.replaceAll("_", " ");
export const percent = (score: number): string => (score * 100).toFixed(1) + "%";
export const previewSource = (result: PredictionResponse): string => "data:image/png;base64," + result.preview_png_base64;

export function overlayStyle(detection: Detection, width: number, height: number): CSSProperties {
  const [x1, y1, x2, y2] = detection.bbox_xyxy;
  return {
    left: (100 * x1 / width) + "%",
    top: (100 * y1 / height) + "%",
    width: (100 * (x2 - x1) / width) + "%",
    height: (100 * (y2 - y1) / height) + "%",
    borderColor: classColor(detection.class_id),
  };
}

export function predictionJSON(result: PredictionResponse): string {
  const { preview_png_base64: _preview, ...report } = result;
  return JSON.stringify(report, null, 2);
}

function download(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  // Keep the URL alive until the browser has started the download.
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadJSON(result: PredictionResponse): void {
  download(new Blob([predictionJSON(result)], { type: "application/json" }), "steelsight-predictions.json");
}

export async function annotatedPNG(result: PredictionResponse): Promise<Blob> {
  const image = new Image();
  image.src = previewSource(result);
  await image.decode();
  if (image.naturalWidth !== result.width || image.naturalHeight !== result.height) {
    throw new Error("The preview dimensions do not match the detection coordinates.");
  }
  const canvas = document.createElement("canvas");
  canvas.width = result.width;
  canvas.height = result.height;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Image export is unavailable in this browser.");
  context.drawImage(image, 0, 0);
  const fontSize = Math.max(9, Math.round(Math.min(result.width, result.height) / 25));
  context.font = "600 " + fontSize + "px sans-serif";
  context.lineWidth = Math.max(1, fontSize / 7);
  context.textBaseline = "top";
  for (const detection of result.detections) {
    const [x1, y1, x2, y2] = detection.bbox_xyxy;
    const color = classColor(detection.class_id);
    context.strokeStyle = color;
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = classLabel(detection.class_name) + " " + percent(detection.confidence);
    const labelWidth = Math.min(result.width, context.measureText(label).width + 6);
    const left = Math.max(0, Math.min(x1, result.width - labelWidth));
    const top = Math.max(0, Math.min(y1, result.height - fontSize - 4));
    context.fillStyle = color;
    context.fillRect(left, top, labelWidth, fontSize + 4);
    context.fillStyle = "#0c1218";
    context.fillText(label, left + 3, top + 2, Math.max(1, labelWidth - 6));
  }
  return new Promise((resolve, reject) => canvas.toBlob(
    (blob) => blob ? resolve(blob) : reject(new Error("Could not encode the annotated PNG.")), "image/png",
  ));
}

export async function downloadPNG(result: PredictionResponse): Promise<void> {
  download(await annotatedPNG(result), "steelsight-annotated.png");
}
