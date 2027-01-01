import { useState } from "react";
import { useKeyDown } from "../hooks/useKeyDown";
import { loadPickedBook, pickBookFile, pickLibraryFolder } from "../web/webBooks";
import { LibraryBookList } from "./LibraryBookList";
import { BookIcon, CloseIcon, FileIcon, FolderIcon } from "./icons";
import "./LoadBookButton.css";

/** What the buttons are doing: nothing, loading a picked file, showing why it failed, or
 * showing the books of a picked folder. The popover is open in the last two. */
type PickerState =
  | { kind: "closed" }
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "folder"; name: string };

const CLOSED: PickerState = { kind: "closed" };

/** While another book is loaded, a button back to the built-in one. Then two header buttons — one picking a single .txt/.epub, the other a folder (a Calibre
 * library or any folder of books) whose books are then listed in a popover — either way
 * restarting the reading position but keeping the simulated brain's ongoing state. Errors
 * surface in the same popover; it closes via its close button or Escape. */
export function LoadBookButton({ onLoadDefault }: { onLoadDefault?: () => void }) {
  const [pickerState, setPickerState] = useState<PickerState>(CLOSED);
  const isPopoverOpen = pickerState.kind === "error" || pickerState.kind === "folder";
  const closePopover = () => setPickerState(CLOSED);

  useKeyDown("Escape", isPopoverOpen, closePopover);

  async function handlePickFile() {
    const selectedPath = await pickBookFile();
    if (!selectedPath) return;
    setPickerState({ kind: "loading" });
    try {
      await loadPickedBook(selectedPath);
      setPickerState(CLOSED);
    } catch (error) {
      setPickerState({ kind: "error", message: error instanceof Error ? error.message : "Unknown error" });
    }
  }

  async function handlePickFolder() {
    const name = await pickLibraryFolder();
    if (name) setPickerState({ kind: "folder", name });
  }

  const isLoading = pickerState.kind === "loading";

  return (
    <div className="load-book">
      {onLoadDefault && (
        <button className="button" aria-label="Back to Moby-Dick" title="Back to Moby-Dick" onClick={onLoadDefault} disabled={isLoading}>
          <BookIcon />
          <span className="load-book-label">Moby-Dick</span>
        </button>
      )}
      <button className="button" aria-label="Load file" onClick={handlePickFile} disabled={isLoading} aria-busy={isLoading}>
        {isLoading ? <span className="spinner spinner--small" aria-hidden="true" /> : <FileIcon />}
        <span className="load-book-label">{isLoading ? "Loading…" : "Load file"}</span>
      </button>
      <button className="button" aria-label="Load folder" onClick={handlePickFolder} disabled={isLoading}>
        <FolderIcon />
        <span className="load-book-label">Load folder</span>
      </button>

      {isPopoverOpen && (
        <div
          className="load-book-popover"
          role="dialog"
          aria-label={pickerState.kind === "folder" ? "Books in folder" : "Error"}
        >
          <div className="overlay-header load-book-popover-header">
            <div className="overlay-heading load-book-popover-heading">
              <span className="overline">{pickerState.kind === "folder" ? "Folder" : "Couldn't load the book"}</span>
              {pickerState.kind === "folder" && (
                <span className="load-book-popover-title truncate" title={pickerState.name}>
                  {pickerState.name}
                </span>
              )}
            </div>
            <button className="icon-button" onClick={closePopover} aria-label="Close">
              <CloseIcon />
            </button>
          </div>
          {pickerState.kind === "error" && <p className="error-text">{pickerState.message}</p>}
          {pickerState.kind === "folder" && <LibraryBookList key={pickerState.name} />}
        </div>
      )}
    </div>
  );
}
