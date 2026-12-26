import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Relative base so the built SPA works from any static-serving subpath,
// including straight off disk behind a plain file/server mount.
export default defineConfig({
  base: './',
  plugins: [react()],
});
