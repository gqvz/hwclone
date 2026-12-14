import { defineConfig } from 'vitest/config';
import { photoTransfer } from './scripts/photo-transfer';

export default defineConfig({
  base: './',
  plugins: [photoTransfer()],
  server: {
    fs: { allow: ['.', '../shared'] },
  },
  build: { target: 'es2020', chunkSizeWarningLimit: 1500 },
  test: {
    environment: 'happy-dom',
    include: ['tests/**/*.test.ts'],
    setupFiles: ['tests/setup.ts'],
  },
});
