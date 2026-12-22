/** Messages between the page and the simulation worker. */
import type { TickData } from "../types.ts";

/** What the fly does once it finishes reading a book. */
export type AutoplayMode = "off" | "restart" | "shuffle";

/** A playback control sent to the simulation. */
export type ControlMessage =
  | { type: "set_paused"; paused: boolean }
  | { type: "set_words_per_minute"; value: number }
  | { type: "set_autoplay_mode"; mode: AutoplayMode }
  | { type: "forget_memory" };

export type WorkerRequest =
  | { type: "init"; bundleUrl: string }
  | { type: "load_tokens"; tokens: string[] }
  | { type: "restart" }
  | ControlMessage;

export type WorkerResponse =
  | { type: "progress"; loadedBytes: number; totalBytes: number }
  | { type: "tick"; tick: TickData }
  | { type: "shuffle_requested" }
  | { type: "error"; message: string };
