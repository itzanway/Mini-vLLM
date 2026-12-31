import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the dashboard calls the API on its own origin and Vite
// forwards these paths to the backend, so no CORS setup is needed.
const backend = process.env.BACKEND_URL || "http://localhost:8000";
const proxied = ["/v1", "/stats", "/health", "/metrics", "/tokenize", "/detokenize"];

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: Object.fromEntries(proxied.map(path => [path, { target: backend, changeOrigin: true }])),
  },
  build: { outDir: "dist" },
});
