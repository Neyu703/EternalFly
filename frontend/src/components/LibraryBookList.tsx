import { listLibraryBooks } from "../web/webBooks";
import { BookPickList } from "./BookPickList";

/** The books of the picked library folder, each loadable with one click. */
export function LibraryBookList() {
  const books = listLibraryBooks();
  if (books.length === 0) return <p className="empty-text">Pick a folder with .epub or .txt files at the top right.</p>;

  return <BookPickList books={books.map((book) => ({ filePath: book.filePath, title: book.title, subtitle: book.author }))} />;
}
