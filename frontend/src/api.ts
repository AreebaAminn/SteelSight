import type { Health, ModelInfo, PredictionResponse } from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    const body: { detail?: unknown } = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "The inspection service could not complete the request.");
  }
  return response.json() as Promise<T>;
}

export const getHealth = (signal: AbortSignal) => request<Health>("/api/health", { signal });
export const getModel = (signal: AbortSignal) => request<ModelInfo>("/api/model", { signal });
export const inspectImage = (file: File, signal: AbortSignal) =>
  request<PredictionResponse>("/api/predict", {
    method: "POST",
    headers: { "Content-Type": file.type || "application/octet-stream" },
    body: file,
    signal,
  });
