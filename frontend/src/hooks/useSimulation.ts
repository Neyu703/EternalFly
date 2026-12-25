import { useCallback, useEffect, useState } from "react";
import type { ControlMessage } from "../sim/protocol.ts";
import type { TickData } from "../types.ts";
import { listenToSimulation, restartSimulation, sendToSimulation } from "../web/simulationClient.ts";
import { loadRandomBook } from "../web/webBooks.ts";

/** How far the connectome download is; totalBytes is 0 when unknown. */
export type DownloadProgress = { loadedBytes: number; totalBytes: number };

const NO_WORDS: readonly string[] = [];

/** Runs the simulation worker and returns its latest tick (null until the connectome is loaded),
 * the words of the book that tick is about, the download progress, the error that stopped it, a
 * function for sending playback controls and one that starts over after a failure. */
export function useSimulation(): {
  tick: TickData | null;
  words: readonly string[];
  progress: DownloadProgress | null;
  errorMessage: string;
  sendControlMessage: (message: ControlMessage) => void;
  retry: () => void;
} {
  const [tick, setTick] = useState<TickData | null>(null);
  const [words, setWords] = useState(NO_WORDS);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [errorMessage, setErrorMessage] = useState("");

  useEffect(() => {
    // A book is taken over together with its first tick, so both always fit each other.
    let pendingText: string | null = null;
    return listenToSimulation((response) => {
      if (response.type === "tick") {
        if (pendingText !== null) setWords(pendingText.split("\n"));
        pendingText = null;
        setTick(response.tick);
      } else if (response.type === "book") pendingText = response.text;
      else if (response.type === "progress") setProgress(response);
      else if (response.type === "shuffle_requested") void loadRandomBook();
      else setErrorMessage(response.message);
    });
  }, []);

  const sendControlMessage = useCallback((message: ControlMessage) => sendToSimulation(message), []);

  const retry = useCallback(() => {
    restartSimulation();
    setTick(null);
    setWords(NO_WORDS);
    setProgress(null);
    setErrorMessage("");
  }, []);

  return { tick, words, progress, errorMessage, sendControlMessage, retry };
}
