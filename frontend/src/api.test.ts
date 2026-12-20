import { afterEach, describe, expect, it, vi } from "vitest";
import { getHealth } from "./api";
import { apiOrigin, deploymentHeaders } from "./apiConfig";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("deployment configuration", () => {
  it("defaults to same origin and allows explicitly configured HTTPS APIs", () => {
    expect(apiOrigin(undefined)).toBe("");
    expect(apiOrigin("https://api.example.com/")).toBe("https://api.example.com");
    expect(apiOrigin("http://127.0.0.1:8000", true)).toBe("http://127.0.0.1:8000");
  });

  it("rejects unsafe or malformed production origins", () => {
    for (const origin of ["http://api.example.com", "http://localhost:8000", "https://localhost", "//api.example.com", "https://user:pass@api.example.com", "https://api.example.com/path", "https://api.example.com?token=secret"]) {
      expect(() => apiOrigin(origin)).toThrow();
    }
  });

  it("generates an asset CSP permitting only the selected API and local previews", () => {
    expect(deploymentHeaders("")).toContain("connect-src 'self';");
    const headers = deploymentHeaders("https://api.example.com");
    expect(headers).toContain("connect-src 'self' https://api.example.com;");
    expect(headers).toContain("img-src 'self' data: blob:");
    expect(headers).toContain("frame-ancestors 'none'");
  });

  it("uses the configured origin for API requests", async () => {
    vi.stubEnv("VITE_API_BASE_URL", "https://api.example.com");
    const fetchMock = vi.fn(async () => ({ ok: true, json: async () => ({ status: "ready" }) }));
    vi.stubGlobal("fetch", fetchMock);
    await getHealth(new AbortController().signal);
    expect(fetchMock).toHaveBeenCalledWith("https://api.example.com/api/health", expect.objectContaining({ signal: expect.any(AbortSignal) }));
  });
});

describe("network reliability", () => {
  it("gives a clear network error", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    await expect(getHealth(new AbortController().signal)).rejects.toThrow("Unable to reach the inspection service");
  });

  it("aborts a request at its deadline", async () => {
    vi.useFakeTimers();
    vi.stubGlobal("fetch", vi.fn((_url: string, init: RequestInit) => new Promise((_resolve, reject) => {
      init.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
    })));
    const request = getHealth(new AbortController().signal);
    const check = expect(request).rejects.toThrow("The request timed out");
    await vi.advanceTimersByTimeAsync(10_001);
    await check;
  });
});
