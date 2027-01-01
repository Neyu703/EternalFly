/** Keeps each book's memory and the last loaded book in IndexedDB, so they survive reloads. */
import { emptyMemoryData, type MemoryData } from "./memory.ts";
import { hashString } from "./text.ts";

const DATABASE_NAME = "eternalfly";
const STORE_NAME = "book-memory";
// Shares the store with the memories; no book key looks like this.
const LAST_BOOK_KEY = "last-book";

/** Identifies a book by its words, however it was loaded. */
export function bookKeyOf(tokens: string[]): string {
  return `${tokens.length}-${hashString(tokens.join(" ")).toString(16)}`;
}

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE_NAME, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE_NAME);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function run<Result>(mode: IDBTransactionMode, operation: (store: IDBObjectStore) => IDBRequest<Result>): Promise<Result> {
  const database = await openDatabase();
  return new Promise((resolve, reject) => {
    const transaction = database.transaction(STORE_NAME, mode);
    const request = operation(transaction.objectStore(STORE_NAME));
    transaction.oncomplete = () => {
      database.close();
      resolve(request.result);
    };
    transaction.onabort = () => {
      database.close();
      reject(transaction.error);
    };
  });
}

/** The stored memory, or an empty one for a new book or when storage is unavailable. */
export async function loadMemory(bookKey: string): Promise<MemoryData> {
  try {
    return ((await run("readonly", (store) => store.get(bookKey))) as MemoryData | undefined) ?? emptyMemoryData();
  } catch {
    return emptyMemoryData();
  }
}

/** Best effort: private browsing may refuse, then the memory lasts until the tab closes. */
export async function saveMemory(bookKey: string, data: MemoryData): Promise<void> {
  try {
    await run("readwrite", (store) => store.put(data, bookKey));
  } catch (error) {
    console.warn("Couldn't save the fly's memory", error);
  }
}

/** The words of the book loaded last, one per line; null when there is none to restore. */
export async function loadLastBook(): Promise<string | null> {
  try {
    return ((await run("readonly", (store) => store.get(LAST_BOOK_KEY))) as string | undefined) ?? null;
  } catch {
    return null;
  }
}

/** Drops the stored book, so the next visit starts with the default one. */
export async function forgetLastBook(): Promise<void> {
  try {
    await run("readwrite", (store) => store.delete(LAST_BOOK_KEY));
  } catch (error) {
    console.warn("Couldn't forget the book", error);
  }
}

/** Best effort, like saveMemory: without storage the next visit starts with the default book. */
export async function saveLastBook(text: string): Promise<void> {
  try {
    await run("readwrite", (store) => store.put(text, LAST_BOOK_KEY));
  } catch (error) {
    console.warn("Couldn't save the book", error);
  }
}
