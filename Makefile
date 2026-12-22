# Force cmd.exe regardless of which shell `make` itself was launched from (PowerShell,
# cmd, or Git Bash) — recipes below use backslash paths, which only cmd.exe accepts as
# an executable path (Git Bash's sh strips them, cmd.exe rejects forward slashes there).
SHELL := cmd.exe
.SHELLFLAGS := /c

.PHONY: dev web build data install

# Desktop app
dev:
	cd frontend && npm run tauri dev

# Browser version
web:
	cd frontend && npm run dev

build:
	cd frontend && npm run tauri build

# Downloads the FlyWire files and builds frontend\public\data\connectome.bin
data:
	cd backend && .venv\Scripts\python.exe -m scripts.download_connectome
	cd backend && .venv\Scripts\python.exe -m scripts.build_connectome_cache
	cd backend && .venv\Scripts\python.exe -m scripts.export_web_data

install:
	cd backend && python -m venv .venv && .venv\Scripts\pip.exe install -e ".[dev]"
	cd frontend && npm install
