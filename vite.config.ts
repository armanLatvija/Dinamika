import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig} from 'vite';

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      tailwindcss(),
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." (e.g. generate_image output) still resolve
      // in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
      // Serves large static assets from public/ (e.g. >32 MiB .glb models) in
      // small byte slices via ?chunkStart=&chunkEnd= so reverse proxies with a
      // 32 MiB single-response cap never truncate or reject model fetches.
      {
        name: 'serve-large-public-chunks',
        configureServer(server) {
          const publicDir = path.resolve(__dirname, 'public');
          server.middlewares.use((req, res, next) => {
            if (req.method !== 'GET' || !req.url || !req.url.includes('chunkStart=')) {
              next();
              return;
            }
            const parsed = new URL(req.url, 'http://localhost');
            const startParam = parsed.searchParams.get('chunkStart');
            const endParam = parsed.searchParams.get('chunkEnd');
            if (startParam === null || endParam === null) {
              next();
              return;
            }
            const start = Number(startParam);
            const end = Number(endParam);
            if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start) {
              next();
              return;
            }
            let decodedPath: string;
            try {
              decodedPath = decodeURIComponent(parsed.pathname);
            } catch {
              next();
              return;
            }
            const filePath = path.resolve(publicDir, `.${decodedPath}`);
            if (!filePath.startsWith(publicDir + path.sep)) {
              next();
              return;
            }
            let stat: fs.Stats;
            try {
              stat = fs.statSync(filePath);
            } catch {
              next();
              return;
            }
            if (!stat.isFile()) {
              next();
              return;
            }
            if (start >= stat.size) {
              res.statusCode = 416;
              res.end();
              return;
            }
            const clampedEnd = Math.min(end, stat.size - 1);
            const chunkLength = clampedEnd - start + 1;
            res.statusCode = 200;
            res.setHeader(
              'Content-Type',
              filePath.endsWith('.glb') ? 'model/gltf-binary' : 'application/octet-stream',
            );
            res.setHeader('Content-Length', String(chunkLength));
            res.setHeader('X-Total-Size', String(stat.size));
            res.setHeader('Cache-Control', 'no-cache');
            fs.createReadStream(filePath, {start, end: clampedEnd}).pipe(res);
          });
        },
      },
    ],
    // Pre-bundle pre-installed React hook libraries at boot so lazy discovery
    // with HMR disabled cannot split React across mismatched .vite/deps hashes.
    optimizeDeps: {
      include: ['react', 'react-dom', 'react-dom/client', 'lucide-react'],
    },
    resolve: {
      dedupe: ['react', 'react-dom'],
      alias: {
        '@': path.resolve(__dirname, './src'),
      },
    },
    build: {
      target: 'esnext',
    },
    server: {
      host: '0.0.0.0',
      port: 3000,
      allowedHosts: true,
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
