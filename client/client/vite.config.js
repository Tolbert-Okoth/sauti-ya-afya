import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// REACT_APP_ is kept so the Firebase keys already set on Vercel keep working.
export default defineConfig({
  plugins: [react()],
  envPrefix: ['VITE_', 'REACT_APP_'],
  server: { port: 3000 },
  build: { outDir: 'build' },
});
