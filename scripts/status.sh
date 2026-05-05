#!/usr/bin/env bash
# Quick health check for all ANKVERSE processes.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== ANKVERSE STATUS ==="
echo ""

echo "── Ollama ──────────────────────────────────"
if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "  Running"
    curl -s http://localhost:11434/api/tags | python3 -c "
import json,sys
data=json.load(sys.stdin)
for m in data.get('models',[]):
    size_gb = m.get('size',0)/1e9
    print(f\"  {m['name']:<35} {size_gb:.1f} GB\")
" 2>/dev/null || true
else
    echo "  NOT RUNNING — brew services start ollama"
fi

echo ""
echo "── ANKVERSE daemon ─────────────────────────"
if launchctl list | grep -q "com.ankverse.daemon"; then
    PID=$(launchctl list | grep "com.ankverse.daemon" | awk '{print $1}')
    if [ "$PID" != "-" ]; then
        echo "  Running  PID=$PID"
        # memory usage
        RSS=$(ps -o rss= -p "$PID" 2>/dev/null || echo "?")
        if [ "$RSS" != "?" ]; then
            MB=$(( RSS / 1024 ))
            echo "  Memory: ${MB} MB"
        fi
    else
        echo "  Loaded but not running (check log)"
    fi
else
    echo "  NOT LOADED — bash scripts/install_launchd.sh"
fi

echo ""
echo "── Memory store ────────────────────────────"
DB="$ROOT/data/memory.db"
if [ -f "$DB" ]; then
    EPISODES=$(sqlite3 "$DB" "SELECT COUNT(*) FROM episodes;" 2>/dev/null || echo "?")
    INTERACTIONS=$(sqlite3 "$DB" "SELECT COUNT(*) FROM interaction_log;" 2>/dev/null || echo "?")
    TRAITS=$(sqlite3 "$DB" "SELECT COUNT(*) FROM traits;" 2>/dev/null || echo "?")
    PREDS=$(sqlite3 "$DB" "SELECT COUNT(*) FROM predictions WHERE outcome IS NULL;" 2>/dev/null || echo "?")
    ACC=$(sqlite3 "$DB" "SELECT ROUND(AVG(accurate)*100,1)||'%' FROM predictions WHERE accurate IS NOT NULL;" 2>/dev/null || echo "N/A")
    DB_SIZE=$(du -sh "$DB" 2>/dev/null | cut -f1)
    echo "  Episodes:           $EPISODES"
    echo "  Interactions:       $INTERACTIONS"
    echo "  Traits:             $TRAITS"
    echo "  Active predictions: $PREDS"
    echo "  Prediction acc:     $ACC"
    echo "  DB size:            $DB_SIZE"
else
    echo "  Database not initialised yet."
fi

echo ""
echo "── Log tail ────────────────────────────────"
LOG="$ROOT/data/logs/daemon.log"
if [ -f "$LOG" ]; then
    tail -5 "$LOG" | sed 's/^/  /'
else
    echo "  No log yet."
fi
echo ""
