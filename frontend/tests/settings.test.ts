import assert from "node:assert/strict";
import { test } from "node:test";
import { loadSettings, saveSetting } from "../src/utils/settings.ts";

function useStorage(storage: Pick<Storage, "getItem" | "setItem">): void {
  Object.defineProperty(globalThis, "localStorage", { value: storage, configurable: true });
}

function memoryStorage() {
  const values = new Map<string, string>();
  return {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => void values.set(key, value),
  };
}

const DEFAULTS = { wordsPerMinute: 150, autoplayMode: "restart" };

test("saved settings come back", () => {
  useStorage(memoryStorage());
  assert.deepEqual(loadSettings(), DEFAULTS);
  saveSetting("wordsPerMinute", 420);
  saveSetting("autoplayMode", "shuffle");
  assert.deepEqual(loadSettings(), { wordsPerMinute: 420, autoplayMode: "shuffle" });
});

test("invalid or refused storage falls back to the defaults", (t) => {
  t.mock.method(console, "warn", () => {});
  useStorage({ getItem: () => "-1", setItem: () => {} });
  assert.deepEqual(loadSettings(), DEFAULTS);
  const refuse = () => {
    throw new Error("denied");
  };
  useStorage({ getItem: refuse, setItem: refuse });
  assert.deepEqual(loadSettings(), DEFAULTS);
  assert.doesNotThrow(() => saveSetting("wordsPerMinute", 60));
});
