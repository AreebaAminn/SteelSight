import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { getHealth, getModel, inspectImage } from "./api";
import type { Health, ModelInfo, PredictionResponse } from "./types";
import { classColor, classLabel, downloadJSON, downloadPNG, overlayStyle, percent, previewSource } from "./visualization";

const emptyMessage = "No defects detected above the configured confidence threshold.";
const reviewMessage = "Human review required. This research tool has no industrial quality-control certification.";

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected error occurred.";
}

function Research({ info }: { info: ModelInfo | null }) {
  if (!info) return <section className="panel"><h2>Model information unavailable</h2><p>Start the local inspection backend to view its verified model details.</p></section>;
  const metrics = info.evaluation;
  return (
    <div className="research-grid">
      <section className="panel research-wide">
        <div className="section-head"><h2>Independent evaluation</h2><span className="tag">{metrics.dataset} · {metrics.test_images} held-out images</span></div>
        <div className="metric-grid">
          {[
            ["mAP50:95", metrics.map50_95.toFixed(6)], ["AP50", metrics.ap50.toFixed(6)], ["AP75", metrics.ap75.toFixed(6)],
            ["Precision", (metrics.precision * 100).toFixed(2) + "%"], ["Recall", (metrics.recall * 100).toFixed(2) + "%"],
          ].map(([label, value]) => <div className="metric" key={label}><span>{label}</span><strong>{value}</strong></div>)}
        </div>
        <p className="muted">COCO AP uses all native predictions. Precision and recall are measured at confidence {metrics.confidence_threshold.toFixed(2)} and IoU {metrics.match_iou.toFixed(2)} on the independent test set.</p>
        <p>These measurements describe the NEU-DET benchmark. Performance on an arbitrary upload or production steel line is unestablished.</p>
      </section>
      <section className="panel">
        <h2>Frozen detector</h2>
        <p className="model-title">{info.model.name}</p>
        <dl className="details">
          <div><dt>Selected epoch</dt><dd>{info.model.epoch}</dd></div>
          <div><dt>Model resize</dt><dd>{info.input_resolution} px</dd></div>
          <div><dt>Native score floor</dt><dd>&gt; {info.native_score_floor.toFixed(2)}</dd></div>
          <div><dt>Native NMS IoU</dt><dd>{info.native_nms_iou.toFixed(2)}</dd></div>
          <div><dt>Detection cap</dt><dd>{info.detection_cap} / image</dd></div>
          <div><dt>Application confidence</dt><dd>≥ {info.confidence_threshold.toFixed(2)}</dd></div>
        </dl>
        <p className="muted text-xs">Checkpoint SHA-256</p><code className="hash">{info.model.checkpoint_sha256}</code>
      </section>
      <section className="panel">
        <h2>Supported defect classes</h2>
        <div className="class-list">
          {info.classes.map((item) => <div key={item.class_id}><span className="swatch" style={{ background: classColor(item.class_id) }} /><span>{classLabel(item.class_name)}</span><span className="muted">ID {item.class_id}</span></div>)}
        </div>
      </section>
      <section className="panel research-wide">
        <h2>Research limitations</h2>
        <ul className="limitations">{info.limits.map((limit) => <li key={limit}>{limit}</li>)}</ul>
      </section>
    </div>
  );
}

function Results({ result, info, busy }: { result: PredictionResponse | null; info: ModelInfo | null; busy: boolean }) {
  const classes = result?.class_counts ?? info?.classes.map((item) => ({ ...item, count: 0 })) ?? [];
  return (
    <aside className="panel results-panel" aria-label="Detection results">
      <div className="section-head"><h2>Detection results</h2><span className="tag">{result ? "Complete" : busy ? "Running" : "Awaiting inspection"}</span></div>
      <div className="result-stats">
        <div><span>Detected regions</span><strong>{result?.detection_count ?? "–"}</strong></div>
        <div><span>Inference time</span><strong>{result ? result.inference_ms.toFixed(1) : "–"}{result && <small> ms</small>}</strong></div>
      </div>
      <h3>Classes</h3>
      <div className="class-list">
        {classes.map((item) => <div key={item.class_id}><span className="swatch" style={{ background: classColor(item.class_id) }} /><span>{classLabel(item.class_name)}</span><strong>{result ? item.count : "–"}</strong></div>)}
      </div>
      <h3>Detected regions</h3>
      {!result && <p className="muted">{busy ? "Analyzing the uploaded surface…" : "Run an inspection to view locations and confidence scores."}</p>}
      {result?.detection_count === 0 && <p className="empty-result" role="status">{emptyMessage}</p>}
      {result && result.detection_count > 0 && <ol className="detections">
        {result.detections.map((detection, index) => (
          <li key={index}>
            <div className="detection-heading"><span className="swatch" style={{ background: classColor(detection.class_id) }} /><strong>{classLabel(detection.class_name)}</strong><span className="score">{percent(detection.confidence)}</span></div>
            <span className="coordinates">[{detection.bbox_xyxy.map((coordinate) => coordinate.toFixed(1)).join(", ")}]</span>
          </li>
        ))}
      </ol>}
      {result && <p className="muted text-xs">Coordinates are zero-based XYXY pixel edges in the displayed image. Scores are uncalibrated.</p>}
    </aside>
  );
}

export function App() {
  const [page, setPage] = useState<"inspection" | "research">("inspection");
  const [health, setHealth] = useState<Health | null>(null);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [statusError, setStatusError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [showBoxes, setShowBoxes] = useState(true);
  const input = useRef<HTMLInputElement>(null);
  const pending = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setHealth(null);
    setInfo(null);
    setStatusError("");
    async function connect() {
      try {
        const status = await getHealth(controller.signal);
        if (controller.signal.aborted) return;
        setHealth(status);
        if (status.status === "ready") {
          const model = await getModel(controller.signal);
          if (!controller.signal.aborted) setInfo(model);
        } else setStatusError(status.message ?? "The frozen model is unavailable.");
      } catch {
        if (!controller.signal.aborted) setStatusError("Unable to connect to the inspection backend. Check that it is running.");
      }
    }
    void connect();
    return () => controller.abort();
  }, [refresh]);

  useEffect(() => {
    if (!file) { setPreview(""); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => () => pending.current?.abort(), []);

  function reset() {
    pending.current?.abort();
    pending.current = null;
    setBusy(false);
    setFile(null);
    setResult(null);
    setError("");
    setShowBoxes(true);
    if (input.current) input.current.value = "";
  }

  function chooseFile(selected: File | undefined) {
    if (!selected) return;
    reset();
    if (selected.type && !["image/jpeg", "image/png", "application/octet-stream"].includes(selected.type)) {
      setError("Choose a JPEG or PNG image.");
    } else if (selected.size === 0) {
      setError("The selected file is empty.");
    } else if (selected.size > (info?.upload_limits.max_bytes ?? 10 * 1024 * 1024)) {
      setError("Image exceeds the 10 MiB upload limit.");
    } else {
      setFile(selected);
    }
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    chooseFile(event.target.files?.[0]);
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    if (event.dataTransfer.files.length !== 1) {
      setError("Choose one image per inspection.");
      return;
    }
    chooseFile(event.dataTransfer.files[0]);
  }

  async function run() {
    if (!file || !info || busy) return;
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setResult(null);
    setError("");
    try {
      const prediction = await inspectImage(file, controller.signal);
      if (!controller.signal.aborted) {
        setResult(prediction);
        setShowBoxes(true);
      }
    } catch (failure) {
      if (!controller.signal.aborted) setError(errorMessage(failure));
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  async function exportImage() {
    if (!result) return;
    setExporting(true);
    try { await downloadPNG(result); }
    catch (failure) { setError(errorMessage(failure)); }
    finally { setExporting(false); }
  }

  const ready = health?.status === "ready" && info !== null;
  const status = ready ? "Model ready" : statusError ? "Model unavailable" : "Connecting";
  const imageSource = result ? previewSource(result) : preview;
  const frameWidth = result ? Math.min(560, 560 * result.width / result.height) : undefined;

  return (
    <div className="app-shell">
      <header className="topbar">
        <button className="brand" onClick={() => setPage("inspection")} aria-label="SteelSight home">
          <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
          <span>Steel<span className="accent">Sight</span><small>Surface intelligence</small></span>
        </button>
        <nav aria-label="Main navigation">
          <button aria-current={page === "inspection" ? "page" : undefined} onClick={() => setPage("inspection")}>Inspection</button>
          <button aria-current={page === "research" ? "page" : undefined} onClick={() => setPage("research")}>Research / About</button>
        </nav>
        <div className="model-status" role="status"><span className={"status-dot " + (ready ? "ready" : statusError ? "offline" : "")} />{status}{ready && <span className="device">{health.device?.toUpperCase()}</span>}</div>
      </header>
      <main>
        <div className="page-heading">
          <div><h1>{page === "inspection" ? "Surface inspection" : "Model & research"}</h1><p>{page === "inspection" ? "Inspect steel surface images with the frozen defect detector." : "Evaluation evidence, inference settings and research limitations."}</p></div>
          {info && <div className="frozen-label"><span>Frozen model · epoch {info.model.epoch}</span><strong>{info.input_resolution} px / ≥ {percent(info.confidence_threshold)}</strong></div>}
        </div>
        {statusError && <div className="alert" role="alert"><span>{statusError}</span><button className="secondary" onClick={() => setRefresh((value) => value + 1)}>Retry connection</button></div>}
        {page === "research" ? <Research info={info} /> : (
          <div className="workspace">
            <section className="panel inspection-panel">
              <div className="section-head"><h2>Image inspection</h2>{result && <label className="overlay-toggle"><input type="checkbox" checked={showBoxes} onChange={(event) => setShowBoxes(event.target.checked)} /> Show boxes</label>}</div>
              <input id="image-upload" ref={input} type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" onChange={onFileChange} className="sr-only" aria-label="Upload image" tabIndex={-1} />
              {file ? (
                <div className="image-stage">
                  <div className={"image-frame" + (result ? " result-frame" : "")} style={frameWidth === undefined ? undefined : { width: frameWidth }}>
                    {imageSource && <img src={imageSource} alt="Uploaded steel surface" onError={() => { if (!result) setError("The browser could not preview this image. The backend can validate it."); }} />}
                    {result && showBoxes && <div className="overlay-layer" aria-label="Bounding box overlay">
                      {result.detections.map((detection, index) => (
                        <div key={index} className="detection-box" style={overlayStyle(detection, result.width, result.height)} aria-label={classLabel(detection.class_name) + " " + percent(detection.confidence)}>
                          <span style={{ background: classColor(detection.class_id) }}>{classLabel(detection.class_name)} {percent(detection.confidence)}</span>
                        </div>
                      ))}
                    </div>}
                  </div>
                </div>
              ) : (
                <div className={"dropzone " + (dragging ? "dragging" : "")} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop}>
                  <span className="upload-icon" aria-hidden="true">↑</span>
                  <h3>Drop a steel surface image here</h3>
                  <p>JPEG or PNG · up to 10 MiB</p>
                  <button className="secondary browse" onClick={() => input.current?.click()}>Browse files</button>
                  <span className="muted text-xs">Maximum 4096 px per side · 8 megapixels</span>
                </div>
              )}
              {file && <div className="file-strip"><span className="filename">{file.name}</span><span className="muted">{result ? result.width + " × " + result.height + " px" : (file.size / 1024).toFixed(1) + " KiB"}</span></div>}
              {error && <p className="alert" role="alert">{error}</p>}
              <div className="actions">
                <button className="primary" disabled={!file || !ready || busy} onClick={() => void run()}>{busy ? "Inspecting…" : "Run Inspection"}</button>
                {file && <button className="secondary" onClick={() => input.current?.click()}>Replace image</button>}
                {file && <button className="text-button" onClick={reset}>Reset / inspect another</button>}
              </div>
              <div className="export-row">
                <span className="muted">Export results</span>
                <button className="secondary" disabled={!result || exporting} onClick={() => void exportImage()}>{exporting ? "Preparing PNG…" : "Download PNG"}</button>
                <button className="secondary" disabled={!result} onClick={() => { if (result) downloadJSON(result); }}>Download JSON</button>
              </div>
              {busy && <p role="status" className="progress-message">Running detector inference. This may take longer on CPU.</p>}
            </section>
            <Results result={result} info={info} busy={busy} />
          </div>
        )}
        <footer className="review"><strong>Research use</strong><span>{reviewMessage}</span></footer>
      </main>
    </div>
  );
}
