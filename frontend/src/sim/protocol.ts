/** Messages between the page and the simulation worker. */
import type { TickData } from "../types.ts";

/** What the fly does once it finishes reading a book. */
export type AutoplayMode = "off" | "restart" | "shuffle";

/** A playback control sent to the simulation. */
export type ControlMessage =
  | { type: "set_paused"; paused: boolean }
  | { type: "set_words_per_minute"; value: number }
  | { type: "set_autoplay_mode"; mode: AutoplayMode }
  | { type: "forget_memory" }
  // Back to the built-in book.
  | { type: "load_default" };

export type WorkerRequest =
  | { type: "init"; bundleUrl: string }
  // The book's words as printed, one per line (one string is far cheaper to copy than 200k).
  | { type: "load_book"; text: string }
  | { type: "restart" }
  | ControlMessage;

export type WorkerResponse =
  | { type: "progress"; loadedBytes: number; totalBytes: number }
  | { type: "tick"; tick: TickData }
  // The words of the book being read, one per line; sent before its first tick.
  | { type: "book"; text: string; isDefault: boolean }
  | { type: "shuffle_requested" }
  | { type: "error"; message: string };
