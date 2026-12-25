import { memo, useEffect, useRef, useState } from "react";
import type { TickData } from "../types";
import { formatDecimal, formatFiringRate, formatPercent } from "../utils/format";
import { appendCapped } from "../utils/array";
import { arousalOf } from "../utils/emotions";
import "./LiveLogPanel.css";

const MAX_LOG_LINES = 200;
// How close to the bottom (px) still counts as "following along", so new lines auto-scroll.
const FOLLOW_THRESHOLD_PX = 24;

/** One logged reaction to a single word, kept small enough to render cheaply in a list. */
type LogLine = {
  lineNumber: number;
  word: string;
  rating0To10: number;
  regionActivity: Record<string, number>;
};

/** HUD card with a live-scrolling table of the fly's per-word reaction: appends one row
 * whenever the current word changes (not every simulation tick), so the user can follow
 * along and see the rating/region activity actually move as new words are read. Only
 * auto-scrolls while the user is at the bottom, so scrolling up to read stays put. */
export function LiveLogPanel({ tick }: { tick: TickData }) {
  const [logLines, setLogLines] = useState<LogLine[]>([]);
  const lastLoggedWordsReadRef = useRef<number | null>(null);
  // Row keys: wordsRead restarts with every book, a running line number never repeats.
  const nextLineNumberRef = useRef(0);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const isFollowingRef = useRef(true);

  useEffect(() => {
    if (!tick.currentWord || tick.wordsRead === lastLoggedWordsReadRef.current) return;
    lastLoggedWordsReadRef.current = tick.wordsRead;
    const logLine = {
      lineNumber: nextLineNumberRef.current++,
      word: tick.currentWord,
      rating0To10: tick.rating0To10,
      regionActivity: tick.regionActivity,
    };
    setLogLines((previousLines) => appendCapped(previousLines, logLine, MAX_LOG_LINES));
  }, [tick]);

  useEffect(() => {
    const container = scrollContainerRef.current;
    if (container && isFollowingRef.current) container.scrollTop = container.scrollHeight;
  }, [logLines]);

  /** Remembers whether the user is at the bottom (following) or has scrolled up to read. */
  function handleScroll() {
    const container = scrollContainerRef.current;
    if (!container) return;
    isFollowingRef.current = container.scrollHeight - container.scrollTop - container.clientHeight < FOLLOW_THRESHOLD_PX;
  }

  return (
    <section className="card live-log" aria-labelledby="live-log-title">
      <div className="card-header">
        <h2 id="live-log-title" className="overline">
          Live log
        </h2>
        <span className="card-meta">Reaction per word</span>
      </div>
      <div className="live-log-scroll" ref={scrollContainerRef} onScroll={handleScroll}>
        {logLines.length === 0 ? (
          <p className="empty-text">Waiting for words…</p>
        ) : (
          <table className="live-log-table">
            <thead>
              <tr>
                <th scope="col">Word</th>
                <th scope="col" title="Dopamine rating (0–10)">
                  Dopamine
                </th>
                <th scope="col" title="Firing rate of the reward dopamine neurons (approach)">
                  Appr.
                </th>
                <th scope="col" title="Firing rate of the punishment dopamine neurons (avoidance)">
                  Avoid.
                </th>
                <th scope="col" title="Arousal: octopamine neuron firing above rest">
                  Arous.
                </th>
              </tr>
            </thead>
            <tbody>
              {logLines.map((line) => (
                <LogRow key={line.lineNumber} line={line} />
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}

/** One logged word. Memoised: a line never changes, and the panel renders on every tick. */
const LogRow = memo(function LogRow({ line }: { line: LogLine }) {
  return (
    <tr>
      <td className="live-log-word">{line.word}</td>
      <td>{formatDecimal(line.rating0To10, 2)}</td>
      <td>{formatFiringRate(line.regionActivity.approach ?? 0)}</td>
      <td>{formatFiringRate(line.regionActivity.avoidance ?? 0)}</td>
      <td>{formatPercent(arousalOf(line.regionActivity))}</td>
    </tr>
  );
});
