# EternalFly

Live spiking simulation of the [FlyWire](https://flywire.ai/) fruit fly connectome
(~139k real neurons, real synaptic connectivity) *reading a book*. Text is tokenized
and fed into the network as input current; a leaky-integrate-and-fire (LIF) simulation
runs on the real connectome and its spiking activity is decoded back into
valence/arousal and per-neuropil brain activity, streamed live to a 3D dashboard.

## Architecture

- **`frontend/`** — React + TypeScript + Three.js (`@react-three/fiber`). One app for both
  releases: the [browser version](https://neyu703.github.io/EternalFly/) and the
  [Tauri](https://tauri.app/) desktop app. The LIF simulation (`src/sim/`) runs in a web
  worker and streams per-tick results (spikes, emotion, brain region activity) to the
  dashboard.
- **`backend/`** — Python. Builds the simulation data from the public FlyWire files and
  exports it as `frontend/public/data/connectome.bin` (gitignored).

## Setup

Requirements: Python 3.13 (only to build the data), Node.js 24, Rust for the desktop app.

```bash
make install
make data
```

## Running

```bash
make web    # browser version, http://localhost:5173
make dev    # desktop app
make build  # desktop installer
```

Books (`.epub`/`.txt`) are picked in the app and never leave the device. "Load folder" also
takes a Calibre library.

## Testing

```bash
cd frontend && npm test
cd backend && .venv\Scripts\pytest.exe
```

## Deployment

`.github/workflows/pages.yml` publishes the browser version on every push to `develop`
(repository setting: Pages → Source: GitHub Actions).

## Versioning

Every commit bumps `version` in `backend/pyproject.toml` (kept in lockstep with
`frontend/package.json`) by one patch level; commit subjects are prefixed
`[vX.Y.Z] type: subject`. Every push to `develop` is tagged and released automatically
(see `.github/workflows/auto-release.yml`) — GitHub's auto-generated release notes are
the changelog.

## License

MIT, see [LICENSE](LICENSE). Third-party material stays under its own terms, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
