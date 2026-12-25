/** The user's books: single picked files and the picked library folder. Works the same in
 * the browser and in the desktop app's webview. */
import { extractEpubText } from "../books/epub.ts";
import { libraryBooksOf, type LibraryBook } from "../books/library.ts";
import { plainTextStory } from "../books/storyStart.ts";
import { splitWords } from "../sim/text.ts";
import { sendToSimulation } from "./simulationClient.ts";

const pickedFiles = new Map<string, File>();
let libraryBooks: LibraryBook[] = [];

function register(file: File): string {
  const path = file.webkitRelativePath || file.name;
  pickedFiles.set(path, file);
  return path;
}

function openFileDialog(configure: (input: HTMLInputElement) => void): Promise<File[]> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    configure(input);
    input.onchange = () => resolve(Array.from(input.files ?? []));
    input.oncancel = () => resolve([]);
    input.click();
  });
}

/** Lets the user pick a book file; returns its key, or null when cancelled. */
export async function pickBookFile(): Promise<string | null> {
  const [file] = await openFileDialog((input) => {
    input.accept = ".epub,.txt";
  });
  return file ? register(file) : null;
}

/** Lets the user pick a folder (a Calibre library or any folder of books), which becomes
 * the library; returns its name, or null when cancelled or empty. */
export async function pickLibraryFolder(): Promise<string | null> {
  const files = await openFileDialog((input) => {
    input.webkitdirectory = true;
  });
  if (files.length === 0) return null;
  files.forEach(register);
  libraryBooks = libraryBooksOf(files.map((file) => file.webkitRelativePath));
  return files[0].webkitRelativePath.split("/")[0];
}

export function listLibraryBooks(): LibraryBook[] {
  return libraryBooks;
}

async function readStory(file: File): Promise<string> {
  const buffer = await file.arrayBuffer();
  if (/\.epub$/i.test(file.name)) return extractEpubText(buffer);
  if (/\.txt$/i.test(file.name)) return plainTextStory(new TextDecoder("utf-8", { fatal: true }).decode(buffer));
  throw new Error(`Unsupported file type: ${file.name}`);
}

/** Parses a picked book and hands its words to the simulation. */
export async function loadPickedBook(path: string): Promise<void> {
  const file = pickedFiles.get(path);
  if (!file) throw new Error("Pick the book again.");
  const words = splitWords(await readStory(file));
  if (words.length === 0) throw new Error("This book has no readable words.");
  sendToSimulation({ type: "load_book", text: words.join("\n") });
}

/** Autoplay "shuffle": a random book of the library. Without one, or if it can't be read,
 * the current book starts over. */
export async function loadRandomBook(): Promise<void> {
  const restart = () => sendToSimulation({ type: "restart" });
  const book = libraryBooks[Math.floor(Math.random() * libraryBooks.length)];
  if (!book) return restart();
  await loadPickedBook(book.filePath).catch(restart);
}
