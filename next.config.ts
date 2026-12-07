import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // нативні/WASM-залежності не бандлимо — вони працюють лише в Node
  serverExternalPackages: ["mupdf", "sharp", "tesseract.js", "@tesseract.js-data/deu"],
  experimental: {
    serverActions: { bodySizeLimit: "60mb" },
  },
  outputFileTracingIncludes: {
    "/[lang]": ["./node_modules/@tesseract.js-data/deu/4.0.0_best_int/**/*"],
    "/api/analyze": ["./node_modules/@tesseract.js-data/deu/4.0.0_best_int/**/*"],
  },
};

export default nextConfig;
