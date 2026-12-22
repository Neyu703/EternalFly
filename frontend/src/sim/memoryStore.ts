/** Keeps each book's memory in IndexedDB, so it survives reloads. */
import { emptyMemoryData, type MemoryData } from "./memory.ts";
import { hashString } from "./text.ts";

const DATABASE_NAME = "eternalfly";
const STORE_NAME = "book-memory";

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
