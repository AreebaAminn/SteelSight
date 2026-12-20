import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vitest/config";
import { loadEnv } from "vite";
import { apiOrigin, deploymentHeaders } from "./src/apiConfig";

const proxy = { "/api": "http://127.0.0.1:8000" };

export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, ".", "VITE_");
  const origin = apiOrigin(env.VITE_API_BASE_URL, command === "serve");
  return {
    plugins: [
      react(), tailwindcss(),
      {
        name: "steelsight-deployment-headers",
        apply: "build",
        generateBundle() {
          this.emitFile({ type: "asset", fileName: "_headers", source: deploymentHeaders(origin) });
        },
      },
    ],
    server: { host: "127.0.0.1", port: 5173, strictPort: true, proxy },
    preview: { host: "127.0.0.1", port: 5173, strictPort: true, proxy },
    test: { environment: "jsdom" },
  };
});
