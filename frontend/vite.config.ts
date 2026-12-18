import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const apiProxyTarget =
  process.env.VITE_PROXY_TARGET || process.env.VITE_API_URL || 'http://127.0.0.1:8001'
const wsProxyTarget =
  process.env.VITE_WS_PROXY_TARGET || process.env.VITE_WS_URL || 'ws://127.0.0.1:8001'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: apiProxyTarget,
        changeOrigin: true,
        secure: false,
      },
      '/ws': {
        target: wsProxyTarget,
        ws: true,
      },
    },
  },
})