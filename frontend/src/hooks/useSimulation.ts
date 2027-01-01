import { useCallback, useEffect, useState } from "react";
import type { ControlMessage } from "../sim/protocol.ts";
import type { TickData } from "../types.ts";
import { listenToSimulation, restartSimulation, sendToSimulation } from "../web/simulationClient.ts";
import { loadRandomBook } from "../web/webBooks.ts";

/** How far the connectome download is; totalBytes is 0 when unknown. */
export type DownloadProgress = { loadedBytes: number; totalBytes: number };

const NO_WORDS: readonly string[] = [];

/** Runs the simulation worker and returns its latest tick (null until the connectome is loaded),
 * the words of the book that tick is about and whether it is the built-in one, the download progress, the error that stopped it, a
 * function for sending playback controls and one that starts over after a failure. */
export function useSimulation(): {
  tick: TickData | null;
  words: readonly string[];
  isDefaultBook: boolean;
  progress: DownloadProgress | null;
  errorMessage: string;
  sendControlMessage: (message: ControlMessage) => void;
  retry: () => void;
} {
  const [tick, setTick] = useState<TickData | null>(null);
  const [words, setWords] = useState(NO_WORDS);
  const [isDefaultBook, setIsDefaultBook] = useState(true);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [errorMessage, setErrorMessage] = useState("");

  useEffect(() => {
    // A book is taken over together with its first tick, so both always fit each other.
    let pendingBook: { text: string; isDefault: boolean } | null = null;
    return listenToSimulation((response) => {
      if (response.type === "tick") {
        if (pendingBook) {
          setWords(pendingBook.text.split("\n"));
          setIsDefaultBook(pendingBook.isDefault);
        }
        pendingBook = null;
        setTick(response.tick);
      } else if (response.type === "book") pendingBook = response;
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
    setIsDefaultBook(true);
    setProgress(null);
    setErrorMessage("");
  }, []);

  return { tick, words, isDefaultBook, progress, errorMessage, sendControlMessage, retry };
}
