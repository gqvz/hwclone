import { defineConfig } from 'vitest/config';

export default defineConfig({
  base: './',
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
