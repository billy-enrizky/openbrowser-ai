import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
    // Long click-through tests need more than the default 5 seconds on a busy machine.
    testTimeout: 30_000,
  },
});
