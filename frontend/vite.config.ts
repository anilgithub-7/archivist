import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Proxy keeps the browser on one origin in dev, so there is no CORS
    // preflight on every request and tokens are never sent cross-site.
    proxy: {
      "/api": { target: "http://127.0.0.1:8077", changeOrigin: true },
    },
  },
});
