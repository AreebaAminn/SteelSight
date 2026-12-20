import type { Health, ModelInfo, PredictionResponse } from "./types";
import { apiOrigin } from "./apiConfig";

async function request<T>(path: string, init: RequestInit, timeoutMs = 10_000): Promise<T> {
  const base = apiOrigin(import.meta.env.VITE_API_BASE_URL, import.meta.env.DEV);
  const controller = new AbortController();
  const cancel = () => controller.abort();
  init.signal?.addEventListener("abort", cancel, { once: true });
  if (init.signal?.aborted) cancel();
  const timeout = window.setTimeout(cancel, timeoutMs);
  try {
    const response = await fetch(base + path, { ...init, signal: controller.signal });
    if (!response.ok) {
      const body: { detail?: unknown } = await response.json().catch(() => ({}));
      if (controller.signal.aborted) throw new Error("Request ended.");
      throw new Error(typeof body.detail === "string" ? body.detail : "The inspection service could not complete the request.");
    }
    try { return await response.json() as T; }
    catch { throw new Error("The inspection service returned an invalid response."); }
  } catch (error) {
    if (!init.signal?.aborted && controller.signal.aborted) throw new Error("The request timed out. Please try again.");
    if (error instanceof TypeError) throw new Error("Unable to reach the inspection service. Check your connection and try again.");
    throw error;
  } finally {
    window.clearTimeout(timeout);
    init.signal?.removeEventListener("abort", cancel);
  }
}

export const getHealth = (signal: AbortSignal) => request<Health>("/api/health", { signal });
export const getModel = (signal: AbortSignal) => request<ModelInfo>("/api/model", { signal });
export const inspectImage = (file: File, signal: AbortSignal) =>
  request<PredictionResponse>("/api/predict", {
    method: "POST",
    headers: { "Content-Type": file.type || "application/octet-stream" },
    body: file,
    signal,
  }, 100_000);
