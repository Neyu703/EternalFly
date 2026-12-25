import { useCallback, useEffect, useState } from "react";
import type { ControlMessage } from "../sim/protocol.ts";
import type { TickData } from "../types.ts";
import { listenToSimulation, restartSimulation, sendToSimulation } from "../web/simulationClient.ts";
import { loadRandomBook } from "../web/webBooks.ts";

/** How far the connectome download is; totalBytes is 0 when unknown. */
export type DownloadProgress = { loadedBytes: number; totalBytes: number };

/** Runs the simulation worker and returns its latest tick (null until the connectome is
 * loaded), the download progress, the error that stopped it, a function for sending
 * playback controls and one that starts over after a failure. */
export function useSimulation(): {
  tick: TickData | null;
  progress: DownloadProgress | null;
  errorMessage: string;
  sendControlMessage: (message: ControlMessage) => void;
  retry: () => void;
} {
  const [tick, setTick] = useState<TickData | null>(null);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [errorMessage, setErrorMessage] = useState("");

  useEffect(
    () =>
      listenToSimulation((response) => {
        if (response.type === "tick") setTick(response.tick);
        else if (response.type === "progress") setProgress(response);
        else if (response.type === "shuffle_requested") void loadRandomBook();
        else setErrorMessage(response.message);
      }),
    [],
  );

  const sendControlMessage = useCallback((message: ControlMessage) => sendToSimulation(message), []);

  const retry = useCallback(() => {
    restartSimulation();
    setTick(null);
    setProgress(null);
    setErrorMessage("");
  }, []);

  return { tick, progress, errorMessage, sendControlMessage, retry };
}
