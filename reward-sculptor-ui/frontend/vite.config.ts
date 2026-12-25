import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "node:path";

// Backend default is port 8000 (see backend/config.py). Override via
// the RS_BACKEND_URL env var if the user runs uvicorn elsewhere.
const BACKEND_URL = process.env.RS_BACKEND_URL ?? "http://localhost:8000";
const BACKEND_WS_URL = BACKEND_URL.replace(/^http/, "ws");

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: BACKEND_URL,
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ""),
      },
      "/ws": {
        target: BACKEND_WS_URL,
        ws: true,
        changeOrigin: true,
        // No rewrite: the backend registers WS routes at
        // `/ws/projects/.../events` + `/ws/.../frames`, so the
        // `/ws/` prefix must reach uvicorn unchanged. Stripping it
        // caused every WS connect to 403 (no route match).
      },
    },
  },
  build: {
    // No manualChunks on purpose. Rollup already gives each `import()` its
    // own chunk. A manual rule also pulls in what a library depends on, which
    // once put React inside the Monaco and Recharts chunks, so every page
    // downloaded both. src/test/bundle.test.ts guards the first load.
    chunkSizeWarningLimit: 2000,
  },
});
