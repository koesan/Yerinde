import { resolve } from "node:path";
import { defineConfig } from "vite";

// The Python service (python -m oda3d.server) processes uploads and stores rooms.
const API = process.env.ODA3D_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  server: {
    host: true,
    port: 5173,
    proxy: { "/api": API, "/photorooms": API, "/userproducts": API },
  },
  // Spark loads its WASM/worker files itself; don't let Vite pre-bundle it
  optimizeDeps: { exclude: ["@sparkjsdev/spark"] },
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 4000,
    rollupOptions: {
      input: {
        index: resolve(import.meta.dirname, "index.html"),   // try products in your room (photo mode)
        ar: resolve(import.meta.dirname, "ar.html"),         // live AR product page
        splat: resolve(import.meta.dirname, "splat.html"),   // Gaussian-splat room viewer (video pipeline)
      },
    },
  },
});
