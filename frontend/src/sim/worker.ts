/** Runs the reading session off the main thread. */
import type { TickData } from "../types.ts";
import { downloadBundle, parseBundle } from "./bundle.ts";
import { BookMemory } from "./memory.ts";
import { bookKeyOf, forgetLastBook, loadLastBook, loadMemory, saveLastBook, saveMemory } from "./memoryStore.ts";
import type { AutoplayMode, WorkerRequest, WorkerResponse } from "./protocol.ts";
import { ReadingSession } from "./session.ts";
import { parseLexicon, splitWords, tokenizeText, tokensOf } from "./text.ts";
// Herman Melville, public domain: the book the fly reads until another one is loaded.
import bookText from "./moby-dick.txt?raw";
import lexiconText from "./vader_lexicon.txt?raw";

const SAVE_INTERVAL_MS = 10_000;

let session: ReadingSession | null = null;
let bookKey = "";
// Book loads run one after the other, so a slow one can't overwrite a later one.
let bookLoading = Promise.resolve();
let autoplayMode: AutoplayMode = "off";
let wasBookFinished = false;
// While paused the session hands out the same tick again, which the page already has.
let sentTick: TickData | null = null;
// Settings and a book sent while the connectome is still downloading.
const pendingRequests: WorkerRequest[] = [];

function send(response: WorkerResponse): void {
  self.postMessage(response);
}

function runTick(activeSession: ReadingSession, intervalMs: number): void {
  const startedAt = performance.now();
  const tick = activeSession.tick();
  if (tick !== sentTick) {
    sentTick = tick;
    send({ type: "tick", tick });
  }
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

function save(): Promise<void> {
  return session ? saveMemory(bookKey, session.memoryData) : Promise.resolve();
}

/** Switches to a loaded book, or to the built-in one when text is null. */
async function openBook(activeSession: ReadingSession, loadedText: string | null): Promise<void> {
  const text = loadedText ?? splitWords(bookText).join("\n");
  const tokens = tokenizeText(text);
  await save();
  const key = bookKeyOf(tokens);
  const memory = new BookMemory(await loadMemory(key));
  activeSession.loadTokens(tokens, memory);
  bookKey = key;
  send({ type: "book", text, isDefault: loadedText === null });
  await (loadedText === null ? forgetLastBook() : saveLastBook(loadedText));
}

async function start(bundleUrl: string): Promise<void> {
  const buffer = await downloadBundle(bundleUrl, (loadedBytes, totalBytes) =>
    send({ type: "progress", loadedBytes, totalBytes }),
  );
  const connectome = parseBundle(buffer);
  const restored = splitWords((await loadLastBook()) ?? "");
  const words = restored.length > 0 ? restored : splitWords(bookText);
  const tokens = tokensOf(words);
  bookKey = bookKeyOf(tokens);
  session = new ReadingSession({
    connectome,
    tokens,
    lexicon: parseLexicon(lexiconText),
    memory: new BookMemory(await loadMemory(bookKey)),
  });
  send({ type: "book", text: words.join("\n"), isDefault: restored.length === 0 });
  setInterval(() => void save(), SAVE_INTERVAL_MS);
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
    void save();
  } else if (request.type === "set_words_per_minute") {
    session.setWordsPerMinute(request.value);
  } else if (request.type === "restart") {
    session.restart();
  } else if (request.type === "forget_memory") {
    session.forget();
    void save();
  } else {
    const activeSession = session;
    const text = request.type === "load_book" ? request.text : null;
    bookLoading = bookLoading.then(() => openBook(activeSession, text));
  }
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => handle(event.data);
