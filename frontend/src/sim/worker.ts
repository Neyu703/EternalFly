/** Runs the reading session off the main thread. */
import { downloadBundle, parseBundle } from "./bundle.ts";
import type { AutoplayMode, WorkerRequest, WorkerResponse } from "./protocol.ts";
import { ReadingSession } from "./session.ts";
import { parseLexicon, tokenizeText } from "./text.ts";
// Herman Melville, public domain: the book the fly reads until another one is loaded.
import bookText from "./moby-dick.txt?raw";
import lexiconText from "./vader_lexicon.txt?raw";

let session: ReadingSession | null = null;
let autoplayMode: AutoplayMode = "off";
let wasBookFinished = false;
// Settings and a book sent while the connectome is still downloading.
const pendingRequests: WorkerRequest[] = [];

function send(response: WorkerResponse): void {
  self.postMessage(response);
}

function runTick(activeSession: ReadingSession, intervalMs: number): void {
  const startedAt = performance.now();
  const tick = activeSession.tick();
  send({ type: "tick", tick });
  // Acts once per finish, or as soon as autoplay is switched on for a finished book.
  if (tick.bookFinished && !wasBookFinished && autoplayMode !== "off") {
    wasBookFinished = true;
    if (autoplayMode === "restart") activeSession.restart();
    else send({ type: "shuffle_requested" });
  } else if (!tick.bookFinished) {
    wasBookFinished = false;
  }
  setTimeout(() => runTick(activeSession, intervalMs), Math.max(0, intervalMs - (performance.now() - startedAt)));
}

async function start(bundleUrl: string): Promise<void> {
  const buffer = await downloadBundle(bundleUrl, (loadedBytes, totalBytes) =>
    send({ type: "progress", loadedBytes, totalBytes }),
  );
  const connectome = parseBundle(buffer);
  session = new ReadingSession({
    connectome,
    tokens: tokenizeText(bookText),
    lexicon: parseLexicon(lexiconText),
  });
  pendingRequests.splice(0).forEach(handle);
  runTick(session, connectome.config.tickIntervalSeconds * 1000);
}

function handle(request: WorkerRequest): void {
  if (request.type === "init") {
    start(request.bundleUrl).catch((error: unknown) =>
      send({ type: "error", message: error instanceof Error ? error.message : String(error) }),
    );
  } else if (request.type === "set_autoplay_mode") {
    autoplayMode = request.mode;
    wasBookFinished = false;
  } else if (!session) {
    pendingRequests.push(request);
  } else if (request.type === "set_paused") {
    session.setPaused(request.paused);
  } else if (request.type === "set_words_per_minute") {
    session.setWordsPerMinute(request.value);
  } else if (request.type === "restart") {
    session.restart();
  } else {
    session.loadTokens(request.tokens);
  }
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => handle(event.data);
