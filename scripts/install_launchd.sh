#!/usr/bin/env bash
# Install or reinstall the ANKVERSE launchd daemon.
# Run once after setup.sh completes.
set -euo pipefail

PLIST_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/launchd/com.ankverse.daemon.plist"
PLIST_DST="$HOME/Library/LaunchAgents/com.ankverse.daemon.plist"
LABEL="com.ankverse.daemon"

echo "=== ANKVERSE launchd install ==="

# Unload existing if present
if launchctl list | grep -q "$LABEL" 2>/dev/null; then
    echo "Unloading existing daemon..."
    launchctl unload "$PLIST_DST" 2>/dev/null || true
fi

echo "Installing plist to $PLIST_DST"
cp "$PLIST_SRC" "$PLIST_DST"

echo "Loading daemon..."
launchctl load "$PLIST_DST"

sleep 2

if launchctl list | grep -q "$LABEL"; then
    PID=$(launchctl list | grep "$LABEL" | awk '{print $1}')
    echo "Daemon running. PID: $PID"
    echo ""
    echo "Useful commands:"
    echo "  Stop:     launchctl stop $LABEL"
    echo "  Start:    launchctl start $LABEL"
    echo "  Unload:   launchctl unload $PLIST_DST"
    echo "  Log:      tail -f $(dirname "$PLIST_SRC")/../data/logs/daemon.log"
else
    echo "WARNING: daemon did not start. Check log:"
    echo "  tail -50 $(dirname "$PLIST_SRC")/../data/logs/daemon.log"
    exit 1
fi
