/** Keeps the playback settings in localStorage, so they survive reloads. */
import type { AutoplayMode } from "../sim/protocol.ts";

export const DEFAULT_WORDS_PER_MINUTE = 150;
const DEFAULT_AUTOPLAY_MODE: AutoplayMode = "restart";
const AUTOPLAY_MODES: readonly AutoplayMode[] = ["restart", "shuffle", "off"];
const KEYS = { wordsPerMinute: "eternalfly.words-per-minute", autoplayMode: "eternalfly.autoplay-mode" } as const;

export type PlaybackSettings = { wordsPerMinute: number; autoplayMode: AutoplayMode };

/** Whether value is a usable reading speed: a finite number of words above zero. */
export function isValidWordsPerMinute(value: number): boolean {
  return Number.isFinite(value) && value > 0;
}

/** The stored settings; the default for each one that is missing, invalid or out of reach. */
export function loadSettings(): PlaybackSettings {
  const read = (key: string): string | null => {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  };
  const wordsPerMinute = Number(read(KEYS.wordsPerMinute));
  const storedMode = read(KEYS.autoplayMode);
  return {
    wordsPerMinute: isValidWordsPerMinute(wordsPerMinute) ? wordsPerMinute : DEFAULT_WORDS_PER_MINUTE,
    autoplayMode: AUTOPLAY_MODES.find((mode) => mode === storedMode) ?? DEFAULT_AUTOPLAY_MODE,
  };
}

/** Best effort: a browser may refuse, then the setting lasts until the tab closes. */
export function saveSetting<Name extends keyof PlaybackSettings>(name: Name, value: PlaybackSettings[Name]): void {
  try {
    localStorage.setItem(KEYS[name], String(value));
  } catch (error) {
    console.warn("Couldn't save the setting", error);
  }
}
