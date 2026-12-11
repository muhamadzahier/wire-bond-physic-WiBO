import fs from 'node:fs'
import path from 'node:path'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

function serveRootModelsPlugin() {
  const modelsDir = path.resolve(__dirname, '../models')
  return {
    name: 'serve-root-models',
    configureServer(server) {
      server.middlewares.use('/models', (req, res, next) => {
        const cleanName = path.basename((req.url || '').split('?')[0])
        if (!cleanName) return next()
        const filePath = path.join(modelsDir, cleanName)
        if (!filePath.startsWith(modelsDir) || !fs.existsSync(filePath)) {
          return next()
        }
        if (cleanName.endsWith('.json')) {
          res.setHeader('Content-Type', 'application/json')
        } else {
          res.setHeader('Content-Type', 'application/octet-stream')
        }
        fs.createReadStream(filePath).pipe(res)
      })
    },
  }
}

export default defineConfig({
  base: './',
  build: {
    outDir: 'dist',
    assetsDir: 'web',
    emptyOutDir: true,
  },
  plugins: [react(), tailwindcss(), serveRootModelsPlugin()],
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
