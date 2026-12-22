/** The page's single handle on the simulation worker. */
import type { WorkerRequest, WorkerResponse } from "../sim/protocol.ts";

type Listener = (response: WorkerResponse) => void;

const listeners = new Set<Listener>();
let worker: Worker | null = null;

function startWorker(): Worker {
  const started = new Worker(new URL("../sim/worker.ts", import.meta.url), { type: "module" });
  started.onmessage = (event: MessageEvent<WorkerResponse>) => listeners.forEach((listener) => listener(event.data));
  started.onerror = () => listeners.forEach((listener) => listener({ type: "error", message: "The simulation crashed." }));
  // Resolved against the page, so the build works under any path.
  const bundleUrl = new URL(`${import.meta.env.BASE_URL}data/connectome.bin`, window.location.href).href;
  started.postMessage({ type: "init", bundleUrl } satisfies WorkerRequest);
  return started;
}

export function sendToSimulation(request: WorkerRequest): void {
  worker ??= startWorker();
  worker.postMessage(request);
}

/** Calls listener for every response; returns the function that stops that. */
export function listenToSimulation(listener: Listener): () => void {
  listeners.add(listener);
  worker ??= startWorker();
  return () => listeners.delete(listener);
}
