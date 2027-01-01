import { useState } from "react";
import { AppHeader, type ConnectionStatus } from "./components/AppHeader";
import { FlyBookScene } from "./components/FlyBookScene";
import { BrainScene } from "./components/BrainScene";
import { SceneBoundary } from "./components/SceneBoundary";
import { SimulationCrashNotice, SimulationStatus } from "./components/SimulationStatus";
import { BOOK_MODEL_URL } from "./components/Book";
import { FLY_MODEL_URL } from "./components/Fly";
import { OUTLINE_MODEL_URL, REGIONS_MODEL_URL } from "./components/BrainGlow";
import { ReadingStatus } from "./components/ReadingStatus";
import { NeuralActivityChart } from "./components/NeuralActivityChart";
import { LibraryBookList } from "./components/LibraryBookList";
import { HudPanel } from "./components/HudPanel";
import { Swatch } from "./components/Swatch";
import { BookOverviewPanel } from "./components/BookOverviewPanel";
import { useSimulation } from "./hooks/useSimulation";
import { useBookHistory } from "./hooks/useBookHistory";
import { useKeyDown } from "./hooks/useKeyDown";
import { arousalOf } from "./utils/emotions";
import { ViewTabs, type View } from "./components/ViewTabs";
import { PauseIcon, PlayIcon } from "./components/icons";
import { useMediaQuery } from "./hooks/useMediaQuery";
import "./App.css";
import "./mobile.css";

// Phones, upright or sideways: they get one view at a time (see mobile.css).
const COMPACT_QUERY = "(max-width: 599px), (max-height: 480px) and (pointer: coarse)";
// What each 3D view loads, for retrying after a failed download.
const READER_MODEL_URLS = [BOOK_MODEL_URL, FLY_MODEL_URL];
const BRAIN_MODEL_URLS = [OUTLINE_MODEL_URL, REGIONS_MODEL_URL];

/** Header status: loading until the first tick, disconnected once the simulation failed. */
function connectionStatusOf(hasFailed: boolean, isPaused: boolean, hasReceivedTick: boolean): ConnectionStatus {
  if (hasFailed) return "disconnected";
  if (!hasReceivedTick) return "connecting";
  return isPaused ? "paused" : "live";
}

/** Whether a key press belongs to a focused control rather than to the page: Space on a
 * focused button already clicks it, and in a field or dialog it means something else. */
function isFromControl(event: KeyboardEvent): boolean {
  return (
    event.target instanceof Element &&
    event.target.closest("button, input, select, textarea, a, dialog, [contenteditable]") !== null
  );
}

/** Dashboard layout: header on top, the two 3D stages (fly+book, brain) side by side, each
 * with its own live-data footer, and the controls/emotions/log strip below. Owns isPaused
 * (rather than PlaybackControls) so both the play/pause button and the brain stage's
 * sparklines - which freeze while paused - agree on it. */
function App() {
  const { tick, words, isDefaultBook, progress, errorMessage, sendControlMessage, retry } = useSimulation();
  const hasFailed = errorMessage !== "";
  const isCompact = useMediaQuery(COMPACT_QUERY);
  const isTouch = useMediaQuery("(pointer: coarse)");
  const [view, setView] = useState<View>("reader");
  const [isPaused, setIsPaused] = useState(false);
  const { finishedBookHistory, dismissFinishedBookHistory } = useBookHistory(tick);
  // The 3D stages stop animating the reading and the firing while paused or not running.
  const isSimulationFrozen = isPaused || hasFailed || !tick;
  // After a crash the last tick stays on screen; it's dimmed as out of date.
  const isShowingStaleTick = hasFailed && tick !== null;

  function togglePaused() {
    const nextIsPaused = !isPaused;
    setIsPaused(nextIsPaused);
    sendControlMessage({ type: "set_paused", paused: nextIsPaused });
  }

  /** Starts a new simulation after a failed one; it starts unpaused. */
  function restart() {
    setIsPaused(false);
    retry();
  }

  // Space toggles pause anywhere on the page, like in a media player.
  useKeyDown(" ", tick !== null && !hasFailed, (event) => {
    if (event.repeat || isFromControl(event)) return;
    event.preventDefault();
    togglePaused();
  });

  return (
    <div
      className={["app", isCompact && "app--compact", !tick && "app--loading", isShowingStaleTick && "app--stale"]
        .filter(Boolean)
        .join(" ")}
      data-view={view}
    >
      <AppHeader
        connectionStatus={connectionStatusOf(hasFailed, isPaused, tick !== null)}
        onLoadDefault={isDefaultBook || hasFailed ? undefined : () => sendControlMessage({ type: "load_default" })}
      />

      <main className="stage">
        <section className="stage-panel stage-panel--reader" aria-label="Reader">
          <StageCaption title="Reader" subtitle="Every word is fed to the simulated brain as input current" hint={isTouch ? "Drag to rotate · Pinch to zoom" : "Drag to rotate · Scroll to zoom"} />
          <div className="stage-canvas">
            <SceneBoundary modelUrls={READER_MODEL_URLS}>
              <FlyBookScene
                words={words}
                wordsRead={tick?.wordsRead ?? 0}
                isPaused={isSimulationFrozen}
                arousal={tick ? arousalOf(tick.regionActivity) : 0}
                isShown={!isCompact || view === "reader"}
              />
            </SceneBoundary>
          </div>
          {tick?.wantsNewBook && (
            <aside className="overlay-panel bored-notice" role="status">
              <p className="bored-notice-title">
                <Swatch color="var(--status-warning)" />
                Ugh, boring — another book?
              </p>
              <p className="bored-notice-text">The fly is losing interest. Load a new book at the top right.</p>
              <LibraryBookList />
            </aside>
          )}
          <div className="stage-footer">{tick && <ReadingStatus tick={tick} />}</div>
        </section>

        <section className="stage-panel stage-panel--brain" aria-label="Brain">
          <StageCaption
            title="Brain"
            subtitle="≈ 139,000 neurons wired as mapped by FlyWire · brighter regions fire more"
            hint={isTouch ? "Tap a region for details · Drag to rotate" : "Click a region for details · Drag to rotate"}
          />
          <div className="stage-canvas">
            <SceneBoundary modelUrls={BRAIN_MODEL_URLS}>
              <BrainScene
                activity={tick?.neuropilActivity}
                isPaused={isSimulationFrozen}
                isShown={!isCompact || view === "brain"}
              />
            </SceneBoundary>
          </div>
          <div className="stage-footer">{tick && <NeuralActivityChart tick={tick} isPaused={isPaused} />}</div>
        </section>
      </main>

      <section className="hud" aria-label="Controls and live data">
        {tick ? (
          <HudPanel tick={tick} isPaused={isPaused} onTogglePaused={togglePaused} sendControlMessage={sendControlMessage} />
        ) : (
          <SimulationStatus errorMessage={errorMessage} progress={progress} onRetry={restart} />
        )}
      </section>

      <p className="credits">
        FlyWire connectome data (CC BY-NC 4.0) · “shy fly” by Maf'j Alvarez (CC BY 3.0) · non-commercial demo
      </p>

      {isCompact && (
        <>
          {tick && (
            <div className="mobile-player">
              <ReadingStatus tick={tick} />
              <button
                className="button button--primary mobile-player-toggle"
                onClick={togglePaused}
                aria-label={isPaused ? "Resume" : "Pause"}
              >
                {isPaused ? <PlayIcon /> : <PauseIcon />}
              </button>
            </div>
          )}
          <ViewTabs view={view} onSelect={setView} />
        </>
      )}

      {isShowingStaleTick && <SimulationCrashNotice message={errorMessage} onRestart={restart} />}

      {finishedBookHistory && (
        <BookOverviewPanel history={finishedBookHistory} onDismiss={dismissFinishedBookHistory} />
      )}
    </div>
  );
}

/** Top-left label of a 3D stage, plus a hover hint on how to interact with it. */
function StageCaption({ title, subtitle, hint }: { title: string; subtitle: string; hint: string }) {
  return (
    <div className="stage-caption-bar">
      <div className="stage-caption">
        <span className="overline">{title}</span>
        <span className="stage-caption-subtitle">{subtitle}</span>
      </div>
      <span className="stage-hint" aria-hidden="true">
        {hint}
      </span>
    </div>
  );
}

export default App;
