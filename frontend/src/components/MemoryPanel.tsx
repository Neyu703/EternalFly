import { useEffect, useState } from "react";
import type { ControlMessage } from "../sim/protocol";
import type { MemoryReport, TickData } from "../types";
import { formatInteger } from "../utils/format";
import "./MemoryPanel.css";

/** How long the "Forget" button waits for its confirming second press. */
const CONFIRM_TIMEOUT_MS = 4000;

/** HUD card with what the fly has learned about the book: where it is, what the word under
 * its eyes has come to mean, and the words it has grown to like or dread. */
export function MemoryPanel({
  tick,
  sendControlMessage,
}: {
  tick: TickData;
  sendControlMessage: (message: ControlMessage) => void;
}) {
  const { memory, currentWord, learnedFeeling } = tick;

  return (
    <section className="card memory-panel" aria-labelledby="memory-panel-title">
      <div className="card-header">
        <h2 id="memory-panel-title" className="overline">
          Memory
        </h2>
        <span className="card-meta">{formatInteger(memory.knownWords)} words known</span>
        <ForgetButton onForget={() => sendControlMessage({ type: "forget_memory" })} />
      </div>
      <dl className="memory-facts">
        <dt>Chapter</dt>
        <dd className="truncate">{chapterText(memory)}</dd>
        <dt>Scene</dt>
        <dd>{formatFeeling(memory.sceneMood)}</dd>
        <dt>This word</dt>
        <dd className="truncate">{currentWord ? `“${currentWord}” · ${formatFeeling(learnedFeeling)}` : "—"}</dd>
        <dt>Likes</dt>
        <dd className="truncate">{wordList(memory.favourites)}</dd>
        <dt>Dreads</dt>
        <dd className="truncate">{wordList(memory.dreads)}</dd>
      </dl>
    </section>
  );
}

/** Erasing hours of reading takes a second press. */
function ForgetButton({ onForget }: { onForget: () => void }) {
  const [isConfirming, setIsConfirming] = useState(false);

  useEffect(() => {
    if (!isConfirming) return;
    const timeout = setTimeout(() => setIsConfirming(false), CONFIRM_TIMEOUT_MS);
    return () => clearTimeout(timeout);
  }, [isConfirming]);

  function handleClick() {
    if (isConfirming) onForget();
    setIsConfirming(!isConfirming);
  }

  return (
    <button className="button memory-forget" onClick={handleClick} title="Erase what was learned about this book">
      {isConfirming ? "Really forget?" : "Forget"}
    </button>
  );
}

function chapterText({ chapter, resembles }: MemoryReport): string {
  if (chapter === null) return "—";
  return resembles === null ? `${chapter}` : `${chapter} · reads like ${resembles}`;
}

/** A feeling from -1 to 1 as a word with its strength. */
function formatFeeling(value: number): string {
  const strength = Math.round(Math.abs(value) * 100);
  if (strength === 0) return "neutral";
  return `${value > 0 ? "good" : "bad"} ${strength}%`;
}

function wordList(words: MemoryReport["favourites"]): string {
  return words.length === 0 ? "still learning" : words.map(({ word }) => word).join(", ");
}
