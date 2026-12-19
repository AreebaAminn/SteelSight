import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import type { ModelInfo, PredictionResponse } from "./types";
import { annotatedPNG, overlayStyle, predictionJSON } from "./visualization";

const classes = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
  .map((class_name, index) => ({ class_name, class_id: index + 1 }));
const model: ModelInfo = {
  model: { name: "Faster R-CNN", architecture: "fixture", epoch: 33, checkpoint_sha256: "a".repeat(64) },
  classes, input_resolution: 640, native_score_floor: .05, native_nms_iou: .5, detection_cap: 100,
  confidence_threshold: .30, evaluation: {
    dataset: "NEU-DET", test_images: 270, map50_95: .371378, ap50: .733572, ap75: .335210,
    confidence_threshold: .30, match_iou: .5, precision: .5494, recall: .782,
  },
  upload_limits: { max_bytes: 10485760, max_pixels: 8000000, max_side: 4096 },
  limits: ["Scores are uncalibrated."],
};
const prediction: PredictionResponse = {
  model: model.model, width: 200, height: 100, confidence_threshold: .30, detection_count: 1,
  inference_ms: 38.1, preview_png_base64: "fixture",
  detections: [{ ...classes[0], confidence: .8, bbox_xyxy: [20, 10, 100, 70] }],
  class_counts: classes.map((item) => ({ ...item, count: item.class_id === 1 ? 1 : 0 })),
};
const upload = new File(["synthetic"], "surface.png", { type: "image/png" });

function mockAPI(result: PredictionResponse = prediction) {
  return vi.fn(async (path: string) => {
    const body = path === "/api/health" ? { status: "ready", device: "cuda", message: null }
      : path === "/api/model" ? model : result;
    return { ok: true, json: async () => body };
  });
}

async function inspect() {
  await screen.findByText("Model ready");
  fireEvent.change(screen.getByLabelText("Upload image"), { target: { files: [upload] } });
  fireEvent.click(screen.getByRole("button", { name: "Run Inspection" }));
}

beforeEach(() => {
  vi.stubGlobal("fetch", mockAPI());
  const url = class extends URL {
    static createObjectURL = vi.fn(() => "blob:fixture");
    static revokeObjectURL = vi.fn();
  };
  vi.stubGlobal("URL", url);
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

describe("inspection workspace", () => {
  it("uploads the selected file, requests inference and renders detections", async () => {
    render(<App />);
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Run Inspection" }).disabled).toBe(true);
    await inspect();
    await screen.findByText("Complete");
    expect(fetch).toHaveBeenCalledWith("/api/predict", expect.objectContaining({ body: upload, method: "POST" }));
    expect(screen.getByText("[20.0, 10.0, 100.0, 70.0]")).toBeTruthy();
    expect(screen.getByLabelText("crazing 80.0%").style.left).toBe("10%");
    expect(screen.getByAltText("Uploaded steel surface").getAttribute("src")).toBe("data:image/png;base64,fixture");
    fireEvent.click(screen.getByLabelText("Show boxes"));
    expect(screen.queryByLabelText("Bounding box overlay")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Reset / inspect another" }));
    expect(screen.queryByText("Complete")).toBeNull();
    expect(screen.getByText("Drop a steel surface image here")).toBeTruthy();
  });

  it("shows the required empty message and human-review warning", async () => {
    vi.stubGlobal("fetch", mockAPI({ ...prediction, detection_count: 0, detections: [], class_counts: classes.map((item) => ({ ...item, count: 0 })) }));
    render(<App />);
    await inspect();
    expect(await screen.findByText("No defects detected above the configured confidence threshold.")).toBeTruthy();
    expect(screen.getByText(/Human review required/)).toBeTruthy();
  });

  it("supports dropping a file and reports unsupported files", async () => {
    render(<App />);
    await screen.findByText("Model ready");
    fireEvent.drop(screen.getByText("Drop a steel surface image here").parentElement!, { dataTransfer: { files: [upload] } });
    expect(await screen.findByText("surface.png")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Upload image"), { target: { files: [new File(["x"], "wrong.gif", { type: "image/gif" })] } });
    expect(screen.getByRole("alert").textContent).toContain("Choose a JPEG or PNG image.");
  });

  it("downloads a structured JSON report and shows research evidence", async () => {
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    render(<App />);
    await inspect();
    await screen.findByText("Complete");
    fireEvent.click(screen.getByRole("button", { name: "Download JSON" }));
    expect(click).toHaveBeenCalledOnce();
    expect(URL.createObjectURL).toHaveBeenCalledWith(expect.any(Blob));
    fireEvent.click(screen.getByRole("button", { name: "Research / About" }));
    expect(screen.getByText("0.371378")).toBeTruthy();
    expect(screen.getByText("54.94%")).toBeTruthy();
    expect(screen.getByText("NEU-DET · 270 held-out images")).toBeTruthy();
  });

  it("handles a rejected inspection", async () => {
    const original = mockAPI();
    vi.stubGlobal("fetch", vi.fn(async (path: string) => path === "/api/predict"
      ? { ok: false, json: async () => ({ detail: "Image is corrupted." }) } : original(path)));
    render(<App />);
    await inspect();
    expect(await screen.findByRole("alert")).toHaveProperty("textContent", "Image is corrupted.");
    await waitFor(() => expect(screen.getByRole<HTMLButtonElement>("button", { name: "Run Inspection" }).disabled).toBe(false));
  });

  it("keeps inspection disabled if the frozen model is unavailable", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => ({
      ok: true, json: async () => ({ status: "unavailable", device: null, message: "Frozen model files are missing." }),
    })));
    render(<App />);
    await screen.findByText("Model unavailable");
    fireEvent.change(screen.getByLabelText("Upload image"), { target: { files: [upload] } });
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Run Inspection" }).disabled).toBe(true);
    expect(screen.getByRole("alert").textContent).toContain("Frozen model files are missing.");
  });
});

describe("visualization and export", () => {
  it("expresses original-coordinate boxes as responsive percentages", () => {
    expect(overlayStyle(prediction.detections[0], 200, 100)).toMatchObject({
      left: "10%", top: "10%", width: "40%", height: "60%",
    });
  });
  it("preserves raw scores, coordinates and metadata in JSON without embedded image pixels", () => {
    const report = JSON.parse(predictionJSON(prediction));
    expect(report.detections).toEqual(prediction.detections);
    expect(report.model).toEqual(prediction.model);
    expect(report.preview_png_base64).toBeUndefined();
  });

  it("renders the exported PNG at original dimensions with original-coordinate boxes", async () => {
    vi.stubGlobal("Image", class {
      src = "";
      naturalWidth = 200;
      naturalHeight = 100;
      decode = vi.fn(async () => {});
    });
    const context = {
      drawImage: vi.fn(), strokeRect: vi.fn(), fillRect: vi.fn(), fillText: vi.fn(),
      measureText: vi.fn(() => ({ width: 70 })),
    };
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(context as unknown as CanvasRenderingContext2D);
    const blob = new Blob(["synthetic PNG"], { type: "image/png" });
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(function (this: HTMLCanvasElement, callback) {
      expect([this.width, this.height]).toEqual([200, 100]);
      callback(blob);
    });
    expect(await annotatedPNG(prediction)).toBe(blob);
    expect(context.strokeRect).toHaveBeenCalledWith(20, 10, 80, 60);
    expect(context.fillText).toHaveBeenCalledWith("crazing 80.0%", expect.any(Number), expect.any(Number), expect.any(Number));
  });
});
