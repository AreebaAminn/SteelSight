/** An optional public API origin. Empty means same-origin /api routing. */
export function apiOrigin(value: string | undefined, development = false): string {
  const origin = value?.trim() ?? "";
  if (!origin) return "";
  let url: URL;
  try { url = new URL(origin); }
  catch { throw new Error("VITE_API_BASE_URL must be an absolute API origin."); }
  const hostname = url.hostname.replace(/\.$/, "");
  const local = hostname === "localhost" || hostname.endsWith(".localhost") || hostname.startsWith("127.") || hostname === "[::1]";
  if (
    url.username || url.password || url.pathname !== "/" || url.search || url.hash ||
    (url.protocol !== "https:" && !(development && local && url.protocol === "http:")) ||
    (!development && local)
  ) throw new Error("VITE_API_BASE_URL must be an HTTPS origin without a path or credentials in production.");
  return url.origin;
}

export function deploymentHeaders(origin: string): string {
  const connect = [ "'self'", origin ].filter(Boolean).join(" ");
  return [
    "/*",
    "  X-Content-Type-Options: nosniff",
    "  X-Frame-Options: DENY",
    "  Referrer-Policy: no-referrer",
    "  Permissions-Policy: camera=(), microphone=(), geolocation=()",
    "  Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src " + connect + "; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; object-src 'none'",
    "",
  ].join("\n");
}
