/** Turns the file paths of a picked folder into its list of books. */

export type LibraryBook = { filePath: string; title: string; author?: string };

// Most preferred format first.
const BOOK_EXTENSIONS = ["epub", "txt"];
// A Calibre library keeps each book in "<library>/<author>/<title> (<id>)/".
const CALIBRE_BOOK_FOLDER_PATTERN = /^(.*) \(\d+\)$/;
const CALIBRE_PATH_DEPTH = 4;

function extensionRank(path: string): number {
  return BOOK_EXTENSIONS.indexOf(path.slice(path.lastIndexOf(".") + 1).toLowerCase());
}

function bookOf(filePath: string): { key: string; book: LibraryBook } {
  const parts = filePath.split("/");
  const calibreFolder = parts.length === CALIBRE_PATH_DEPTH ? CALIBRE_BOOK_FOLDER_PATTERN.exec(parts[2]) : null;
  if (calibreFolder) {
    return { key: parts.slice(0, 3).join("/"), book: { filePath, title: calibreFolder[1], author: parts[1] } };
  }
  return { key: filePath, book: { filePath, title: parts[parts.length - 1] } };
}

/** The .epub and .txt books among paths, sorted by title. A Calibre book available in both
 * formats is listed once, as its EPUB. */
export function libraryBooksOf(paths: string[]): LibraryBook[] {
  const books = new Map<string, LibraryBook>();
  const readable = paths.filter((path) => extensionRank(path) >= 0).sort((a, b) => extensionRank(a) - extensionRank(b));
  for (const path of readable) {
    const { key, book } = bookOf(path);
    if (!books.has(key)) books.set(key, book);
  }
  return [...books.values()].sort((a, b) => a.title.localeCompare(b.title));
}

/** The books whose title or author contain every word of query, whatever the case. */
export function filterBooks(books: LibraryBook[], query: string): LibraryBook[] {
  const terms = query.toLocaleLowerCase().split(/\s+/).filter(Boolean);
  return books.filter(({ title, author = "" }) => {
    const haystack = `${title} ${author}`.toLocaleLowerCase();
    return terms.every((term) => haystack.includes(term));
  });
}
