#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== ANKVERSE Setup ==="
echo "Platform: Apple M2 | Target: fully local, zero cloud"
echo ""

# ─── Homebrew deps ───────────────────────────────────────────────────────────
echo "[1/5] Homebrew dependencies..."
if ! command -v brew &>/dev/null; then
    echo "Homebrew not found. Install from https://brew.sh first."
    exit 1
fi

brew install ollama tesseract portaudio ffmpeg 2>/dev/null || true

# ─── Ollama models ───────────────────────────────────────────────────────────
echo ""
echo "[2/5] Pulling Ollama models (optimized for 8GB M2)..."
brew services start ollama 2>/dev/null || true
sleep 2

# Primary reasoning model — ~2GB in RAM, fast on M2
ollama pull qwen2.5:3b-instruct 2>/dev/null || ollama pull mistral:7b-instruct-q4_K_M

# Vision model for camera/screen analysis — load on demand
ollama pull llava:7b-q4_K_M 2>/dev/null || true

# Embedding model for semantic memory
ollama pull nomic-embed-text 2>/dev/null || true

echo "Models ready."

# ─── Python venv ─────────────────────────────────────────────────────────────
echo ""
echo "[3/5] Python virtual environment..."
if ! command -v python3.11 &>/dev/null; then
    echo "Installing Python 3.11 (recommended for package compatibility)..."
    brew install python@3.11 2>/dev/null || true
fi

PY=$(command -v python3.11 2>/dev/null || command -v python3)
echo "Using: $PY ($($PY --version))"

$PY -m venv .venv
source .venv/bin/activate

pip install --upgrade pip wheel setuptools -q
pip install -r requirements.txt -q

echo "Dependencies installed."

# ─── Permissions notice ───────────────────────────────────────────────────────
echo ""
echo "[4/5] macOS permissions required:"
echo "  • Screen Recording  → System Settings > Privacy & Security > Screen Recording"
echo "  • Microphone        → System Settings > Privacy & Security > Microphone"
echo "  • Camera            → System Settings > Privacy & Security > Camera"
echo "  • Full Disk Access  → System Settings > Privacy & Security > Full Disk Access"
echo "  (Add Terminal or your IDE to each category)"

# ─── Init data dirs ──────────────────────────────────────────────────────────
echo ""
echo "[5/5] Initializing data directories..."
mkdir -p data/{chroma,versions,logs,snapshots}
touch data/.gitkeep

echo ""
echo "=== Setup complete ==="
echo ""
echo "Start ANKVERSE:       source .venv/bin/activate && python main.py"
echo "Daemon mode:          source .venv/bin/activate && python main.py --daemon"
echo "Chat only (no ingest):source .venv/bin/activate && python main.py --chat"
