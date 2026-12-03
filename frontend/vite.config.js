import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The SPA talks to the FastAPI backend directly (VITE_API_BASE, default http://127.0.0.1:8000; CORS is open on the
// backend), so no dev proxy is needed.
export default defineConfig({
  plugins: [react()],
});
