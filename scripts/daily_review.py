#!/usr/bin/env python3
"""
Daily review — generates a rich summary of everything ANKVERSE observed today.
Asks the LLM to synthesize observations into a meaningful end-of-day report.

Run manually:    python scripts/daily_review.py
Append to log:   python scripts/daily_review.py >> data/logs/daily_reviews.md
Specific date:   python scripts/daily_review.py --date 2025-05-01
"""
import sys
import time
import sqlite3
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from core.config import CONFIG


SYNTHESIS_PROMPT = """You are ANKVERSE reviewing today's data to generate an honest, useful daily summary.

TODAY'S DATA:
{observations}

BEHAVIORAL TRAITS ON FILE:
{traits}

ACTIVE PREDICTIONS (check if any are resolving):
{predictions}

Generate a daily review with these sections:

## What You Did Today
Bullet list of the main activities observed (be specific, not vague).

## Focus Quality
Honest assessment of focus and attention quality today. Reference actual camera/screen data.

## Emotional Arc
How your emotional state evolved through the day based on camera observations.

## Patterns Worth Noting
1-2 patterns that stood out today — either repeating something you do often, or something unusual.

## One Thing To Act On
A single concrete action based on what you observed today. Not a vague suggestion. Specific.

## Prediction Check
Review the active predictions. Did any come true, get closer, or get disproven today? Be specific.

Be direct, specific, and honest. Use the actual data. Do not hallucinate details not in the observations."""


def get_day_range(date_str: str | None) -> tuple[float, float]:
    if date_str:
        t = time.strptime(date_str, "%Y-%m-%d")
        start = time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))
    else:
        now = time.localtime()
        start = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, 0, 0, 0, 0, 0, -1))
    end = start + 86400
    return start, end


def fmt_ts(ts: float) -> str:
    return time.strftime("%H:%M", time.localtime(ts))


def main():
    p = argparse.ArgumentParser(description="ANKVERSE daily review")
    p.add_argument("--date", help="Date to review (YYYY-MM-DD, default: today)")
    p.add_argument("--no-llm", action="store_true", help="Print raw data only, skip LLM synthesis")
    args = p.parse_args()

    db_path = CONFIG.memory.db_path
    if not Path(db_path).exists():
        print("Database not found. Start ANKVERSE first.")
        sys.exit(1)

    start_ts, end_ts = get_day_range(args.date)
    date_label = time.strftime("%A, %B %d %Y", time.localtime(start_ts))

    con = sqlite3.connect(db_path, check_same_thread=False)

    # ── fetch today's episodes ────────────────────────────────────────────────
    rows = con.execute(
        "SELECT timestamp, source, summary, content, importance, metadata "
        "FROM episodes WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp ASC",
        (start_ts, end_ts),
    ).fetchall()

    # ── fetch interactions ────────────────────────────────────────────────────
    interactions = con.execute(
        "SELECT timestamp, role, content FROM interaction_log "
        "WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp ASC",
        (start_ts, end_ts),
    ).fetchall()

    # ── fetch traits ──────────────────────────────────────────────────────────
    traits = con.execute(
        "SELECT name, confidence, description FROM traits ORDER BY confidence DESC"
    ).fetchall()

    # ── fetch active predictions ──────────────────────────────────────────────
    predictions = con.execute(
        "SELECT id, horizon_days, confidence, content FROM predictions WHERE outcome IS NULL"
    ).fetchall()

    con.close()

    print(f"\n{'═' * 70}")
    print(f"  ANKVERSE DAILY REVIEW — {date_label}")
    print(f"{'═' * 70}")
    print(f"  Episodes collected: {len(rows)}")
    print(f"  Conversations:      {len([i for i in interactions if i[1] == 'user'])}")

    if not rows and not interactions:
        print("\n  No data for this day.")
        return

    # ── raw episode breakdown ─────────────────────────────────────────────────
    by_source: dict[str, list] = {}
    for r in rows:
        src = r[1]
        by_source.setdefault(src, []).append(r)

    print(f"\n{'─' * 70}")
    print("  RAW OBSERVATIONS BY SOURCE")
    print(f"{'─' * 70}")
    for src, eps in sorted(by_source.items()):
        print(f"\n  [{src.upper()}]  ({len(eps)} observations)")
        for ep in eps:
            ts = fmt_ts(ep[0])
            text = ep[2] or ep[3] or ""
            imp = ep[4] or 0.0
            print(f"    {ts}  imp={imp:.2f}  {text[:120]}")

    # ── camera state timeline ─────────────────────────────────────────────────
    if "camera" in by_source:
        print(f"\n{'─' * 70}")
        print("  EMOTIONAL STATE TIMELINE")
        print(f"{'─' * 70}")
        state_timeline = []
        for ep in by_source["camera"]:
            try:
                meta = json.loads(ep[5] or "{}")
            except Exception:
                meta = {}
            state = meta.get("emotional_state", "?")
            attention = meta.get("attention", "?")
            signals = meta.get("physical_signals", [])
            state_timeline.append((ep[0], state, attention, signals))

        prev_state = None
        for ts, state, attention, signals in state_timeline:
            if state != prev_state:
                sig_str = f"  [{', '.join(signals[:3])}]" if signals else ""
                print(f"  {fmt_ts(ts)}  {state:<14} {attention}{sig_str}")
                prev_state = state

    # ── conversations ─────────────────────────────────────────────────────────
    if interactions:
        print(f"\n{'─' * 70}")
        print("  CONVERSATIONS")
        print(f"{'─' * 70}")
        for ts, role, content in interactions:
            prefix = "You" if role == "user" else "ANK"
            print(f"  {fmt_ts(ts)}  [{prefix}] {content[:120]}")

    if args.no_llm:
        return

    # ── LLM synthesis ─────────────────────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("  SYNTHESIS  (generating...)")
    print(f"{'─' * 70}\n")

    obs_lines = []
    for r in rows:
        ts = fmt_ts(r[0])
        text = r[2] or r[3] or ""
        obs_lines.append(f"[{ts}] ({r[1]}) {text[:200]}")
    for ts, role, content in interactions:
        obs_lines.append(f"[{fmt_ts(ts)}] (conversation/{role}) {content[:150]}")

    traits_str = "\n".join(
        f"• {t[0]} ({t[1]:.0%}): {t[2]}" for t in traits
    ) or "None identified yet."

    preds_str = "\n".join(
        f"• #{p[0]} ({p[1]}d, {p[2]:.0%}): {p[3]}" for p in predictions[:10]
    ) or "None active."

    try:
        from core.llm import LLM_INSTANCE
        LLM_INSTANCE.wait_for_ollama(timeout=8)
        synthesis = LLM_INSTANCE.complete(
            SYNTHESIS_PROMPT.format(
                observations="\n".join(obs_lines[:80]),
                traits=traits_str,
                predictions=preds_str,
            ),
            temperature=0.5,
        )
        print(synthesis)
    except Exception as e:
        print(f"  LLM synthesis unavailable: {e}")
        print("  Run with --no-llm to skip synthesis.")

    print(f"\n{'═' * 70}\n")


if __name__ == "__main__":
    main()
