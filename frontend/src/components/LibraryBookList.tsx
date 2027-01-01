import { useState } from "react";
import { filterBooks } from "../books/library";
import { listLibraryBooks } from "../web/webBooks";
import { BookPickList } from "./BookPickList";

/** The books of the picked library folder, searchable and each loadable with one click. */
export function LibraryBookList() {
  const [query, setQuery] = useState("");
  const books = listLibraryBooks();
  if (books.length === 0) return <p className="empty-text">Pick a folder with .epub or .txt files at the top right.</p>;

  const matches = filterBooks(books, query);

  return (
    <>
      <input
        type="search"
        className="input book-search"
        placeholder="Search title or author"
        aria-label="Search title or author"
        value={query}
        onChange={(event) => setQuery(event.target.value)}
      />
      {matches.length === 0 && (
        <p className="empty-text" role="status">
          No book matches.
        </p>
      )}
      <BookPickList books={matches.map((book) => ({ filePath: book.filePath, title: book.title, subtitle: book.author }))} />
    </>
  );
}
