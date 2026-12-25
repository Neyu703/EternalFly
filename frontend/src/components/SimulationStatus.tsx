import type { DownloadProgress } from "../hooks/useSimulation";
import "./SimulationStatus.css";

/** Bytes as whole megabytes, e.g. "35 MB". */
function formatMegabytes(bytes: number): string {
  return `${(bytes / 1e6).toFixed(0)} MB`;
}

/** How much of the connectome has arrived, as shown while loading it. */
function downloadHint(progress: DownloadProgress | null): string {
  if (!progress) return "Starting…";
  const total = progress.totalBytes > 0 ? ` of ${formatMegabytes(progress.totalBytes)}` : "";
  return `Downloading the connectome: ${formatMegabytes(progress.loadedBytes)}${total}`;
}

/** Stands in for the controls until the first tick: how far loading is, or why the
 * simulation couldn't start, with a retry. */
export function SimulationStatus({
  errorMessage,
  progress,
  onRetry,
}: {
  errorMessage: string;
  progress: DownloadProgress | null;
  onRetry: () => void;
}) {
  if (errorMessage) {
    return (
      <div className="simulation-status" role="alert">
        <div>
          <p className="simulation-status-title">Couldn't start the simulation</p>
          <p className="simulation-status-hint">{errorMessage}</p>
        </div>
        <button className="button button--primary" onClick={onRetry}>
          Try again
        </button>
      </div>
    );
  }

  const percent =
    progress && progress.totalBytes > 0
      ? Math.min(100, Math.round((progress.loadedBytes / progress.totalBytes) * 100))
      : undefined;
  return (
    <div className="simulation-status">
      <span className="spinner" aria-hidden="true" />
      <div className="simulation-status-body">
        <p className="simulation-status-title" role="status">Loading the fly's brain…</p>
        <p className="simulation-status-hint">{downloadHint(progress)}</p>
        <div
          className="progress"
          role="progressbar"
          aria-label="Connectome download"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
        >
          <div className="progress-fill simulation-status-fill" style={{ width: `${percent ?? 0}%` }} />
        </div>
      </div>
    </div>
  );
}

/** Floats over the page when a running simulation dies; the last tick stays behind it. */
export function SimulationCrashNotice({ message, onRestart }: { message: string; onRestart: () => void }) {
  return (
    <div className="simulation-crash" role="alert">
      <p className="simulation-status-hint">{message}</p>
      <button className="button button--primary" onClick={onRestart}>
        Start again
      </button>
    </div>
  );
}
