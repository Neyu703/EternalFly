/** The page's single handle on the simulation worker. */
import type { WorkerRequest, WorkerResponse } from "../sim/protocol.ts";

type Listener = (response: WorkerResponse) => void;

const listeners = new Set<Listener>();
let worker: Worker | null = null;
// The book in use, for handing it to a restarted worker.
let lastBookRequest: WorkerRequest | null = null;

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
  if (request.type === "load_book" || request.type === "load_default") lastBookRequest = request;
  worker ??= startWorker();
  worker.postMessage(request);
}

/** Replaces a failed worker with a new one, which reads the same book again. */
export function restartSimulation(): void {
  worker?.terminate();
  worker = startWorker();
  if (lastBookRequest) worker.postMessage(lastBookRequest);
}

/** Calls listener for every response; returns the function that stops that. */
export function listenToSimulation(listener: Listener): () => void {
  listeners.add(listener);
  worker ??= startWorker();
  return () => listeners.delete(listener);
}
