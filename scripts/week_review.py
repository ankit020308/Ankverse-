#!/usr/bin/env python3
"""
Weekly review — strategic synthesis of the past 7 days.
Looks for patterns across days, compares to prior week, checks prediction accuracy.

Run:  python scripts/week_review.py
      python scripts/week_review.py --weeks-ago 1
"""
import sys
import time
import sqlite3
import argparse
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from core.config import CONFIG

WEEK_SYNTHESIS_PROMPT = """You are ANKVERSE generating a weekly strategic review.
You have observed this person for the past 7 days.

WEEKLY OBSERVATIONS SUMMARY:
{obs_summary}

EMOTIONAL STATE DISTRIBUTION THIS WEEK:
{emotional_dist}

APP USAGE PATTERNS:
{app_usage}

PRODUCTIVITY WINDOWS (focus blocks):
{focus_blocks}

BEHAVIORAL TRAITS ON FILE:
{traits}

PREDICTIONS MADE THIS WEEK:
{predictions_made}

PREDICTIONS RESOLVED THIS WEEK:
{predictions_resolved}

Generate a strategic weekly review:

## Week in Summary
2-3 sentences. What kind of week was it really? Not "you worked on X" but "this was a week where..."

## Your Best Window
When were you most effective this week? What conditions were present?

## Your Worst Pattern
The one recurring thing that cost you the most time or energy. Be specific.

## What Your Data Is Telling You
1-2 patterns visible in the data that you probably haven't consciously noticed.

## Prediction Audit
How accurate were this week's predictions? What did you get wrong about yourself?

## One Priority for Next Week
Based on everything observed: the single highest-leverage thing to do differently next week.
No list. One thing. Explain why.

Be direct. Use the data. No generic advice."""


def get_week_range(weeks_ago: int = 0) -> tuple[float, float]:
    now = time.time()
    # go to start of today's day first
    today_local = time.localtime(now)
    today_midnight = time.mktime((
        today_local.tm_year, today_local.tm_mon, today_local.tm_mday,
        0, 0, 0, 0, 0, -1
    ))
    end = today_midnight - weeks_ago * 7 * 86400
    start = end - 7 * 86400
    return start, end


def fmt_ts(ts: float) -> str:
    return time.strftime("%a %H:%M", time.localtime(ts))


def fmt_date(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts))


def main():
    p = argparse.ArgumentParser(description="ANKVERSE weekly review")
    p.add_argument("--weeks-ago", type=int, default=0,
                   help="0 = this week (Mon–today), 1 = last week, etc.")
    p.add_argument("--no-llm", action="store_true", help="Skip LLM synthesis, print raw data")
    args = p.parse_args()

    db_path = CONFIG.memory.db_path
    if not Path(db_path).exists():
        print("Database not found. Start ANKVERSE first.")
        sys.exit(1)

    start_ts, end_ts = get_week_range(args.weeks_ago)
    week_label = f"{fmt_date(start_ts)} → {fmt_date(end_ts)}"

    con = sqlite3.connect(db_path, check_same_thread=False)

    episodes = con.execute(
        "SELECT timestamp, source, summary, content, importance, metadata "
        "FROM episodes WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp ASC",
        (start_ts, end_ts),
    ).fetchall()

    traits = con.execute(
        "SELECT name, confidence, description FROM traits ORDER BY confidence DESC"
    ).fetchall()

    preds_made = con.execute(
        "SELECT id, horizon_days, confidence, content, accurate, outcome "
        "FROM predictions WHERE created_at >= ? AND created_at < ?",
        (start_ts, end_ts),
    ).fetchall()

    preds_resolved = con.execute(
        "SELECT id, horizon_days, confidence, content, accurate, outcome "
        "FROM predictions WHERE outcome IS NOT NULL "
        "AND rowid IN ("
        "  SELECT rowid FROM predictions WHERE created_at >= ? AND created_at < ?"
        "  UNION "
        "  SELECT rowid FROM predictions WHERE created_at < ? AND outcome IS NOT NULL"
        ")",
        (start_ts, end_ts, start_ts),
    ).fetchall()

    con.close()

    print(f"\n{'═' * 70}")
    print(f"  ANKVERSE WEEKLY REVIEW — {week_label}")
    print(f"{'═' * 70}")
    print(f"  Total episodes:  {len(episodes)}")
    print(f"  Predictions made: {len(preds_made)}")

    if not episodes:
        print("\n  No data for this week.")
        return

    # ── group by day ──────────────────────────────────────────────────────────
    by_day: dict[str, list] = defaultdict(list)
    by_source: dict[str, list] = defaultdict(list)
    for ep in episodes:
        by_day[fmt_date(ep[0])].append(ep)
        by_source[ep[1]].append(ep)

    print(f"\n{'─' * 70}")
    print("  DAILY BREAKDOWN")
    print(f"{'─' * 70}")
    for day in sorted(by_day):
        day_eps = by_day[day]
        src_counts = defaultdict(int)
        for ep in day_eps:
            src_counts[ep[1]] += 1
        breakdown = "  ".join(f"{s}:{c}" for s, c in sorted(src_counts.items()))
        print(f"  {day}  {len(day_eps):>3} episodes   {breakdown}")

    # ── emotional arc ─────────────────────────────────────────────────────────
    emotional_counts: dict[str, int] = defaultdict(int)
    focus_blocks: list[tuple[str, float]] = []
    phone_checks_total = 0
    productive_total_min = 0.0
    distraction_total_min = 0.0

    for ep in episodes:
        try:
            meta = json.loads(ep[5] or "{}")
        except Exception:
            meta = {}

        if ep[1] == "camera":
            state = meta.get("emotional_state", "unknown")
            emotional_counts[state] += 1
            msgs = meta.get("mentor_messages", [])
            for msg in msgs:
                if "locked in for" in msg:
                    focus_blocks.append((fmt_ts(ep[0]), ep[0]))
                if "checked your phone" in msg:
                    phone_checks_total += 1

        if ep[1] == "activity":
            productive_total_min += meta.get("productive_minutes", 0.0)
            distraction_total_min += meta.get("distraction_minutes", 0.0)

    print(f"\n{'─' * 70}")
    print("  EMOTIONAL STATE DISTRIBUTION")
    print(f"{'─' * 70}")
    total_cam = sum(emotional_counts.values()) or 1
    for state, cnt in sorted(emotional_counts.items(), key=lambda x: -x[1]):
        bar = "█" * int(cnt / total_cam * 30)
        pct = cnt / total_cam * 100
        print(f"  {state:<16} {cnt:>4}  {pct:>5.1f}%  {bar}")

    print(f"\n{'─' * 70}")
    print("  ACTIVITY SUMMARY")
    print(f"{'─' * 70}")
    print(f"  Productive time: {productive_total_min:.0f} min  "
          f"({productive_total_min/60:.1f}h)")
    print(f"  Distraction time: {distraction_total_min:.0f} min  "
          f"({distraction_total_min/60:.1f}h)")
    if focus_blocks:
        print(f"  Focus blocks detected: {len(focus_blocks)}")
        for label, _ in focus_blocks[:5]:
            print(f"    {label}")

    # ── predictions ───────────────────────────────────────────────────────────
    if preds_made:
        print(f"\n{'─' * 70}")
        print("  PREDICTIONS THIS WEEK")
        print(f"{'─' * 70}")
        for p in preds_made[:15]:
            status = "✓" if p[4] == 1 else ("✗" if p[4] == 0 else "?")
            print(f"  [{status}] ({p[1]}d, {p[2]:.0%}) {p[3][:90]}")
            if p[5]:
                print(f"       outcome: {p[5][:80]}")

    if args.no_llm:
        return

    # ── LLM synthesis ─────────────────────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("  STRATEGIC SYNTHESIS  (generating...)")
    print(f"{'─' * 70}\n")

    obs_lines = []
    for ep in episodes:
        text = ep[2] or ep[3] or ""
        obs_lines.append(f"[{fmt_ts(ep[0])}] ({ep[1]}) {text[:150]}")

    obs_by_day = defaultdict(list)
    for line, ep in zip(obs_lines, episodes):
        obs_by_day[fmt_date(ep[0])].append(line)
    obs_summary = "\n".join(
        f"\n{day}:\n" + "\n".join(lines[:10])
        for day, lines in sorted(obs_by_day.items())
    )

    emotional_dist = "\n".join(
        f"  {s}: {c} observations ({c/total_cam*100:.0f}%)"
        for s, c in sorted(emotional_counts.items(), key=lambda x: -x[1])
    ) or "No camera data."

    app_usage_eps = [ep for ep in episodes if ep[1] == "activity"]
    if app_usage_eps:
        app_totals: dict[str, float] = defaultdict(float)
        for ep in app_usage_eps:
            try:
                meta = json.loads(ep[5] or "{}")
                for app, mins in meta.get("app_breakdown", {}).items():
                    app_totals[app] += mins
            except Exception:
                pass
        app_lines = [
            f"  {app}: {mins:.0f}m"
            for app, mins in sorted(app_totals.items(), key=lambda x: -x[1])[:10]
        ]
        app_usage_str = "\n".join(app_lines)
    else:
        app_usage_str = "No activity data."

    focus_str = (
        "\n".join(f"  {label}" for label, _ in focus_blocks[:10])
        if focus_blocks else "No focus blocks detected."
    )

    traits_str = "\n".join(
        f"• {t[0]} ({t[1]:.0%}): {t[2]}" for t in traits
    ) or "None on file."

    preds_made_str = "\n".join(
        f"• ({p[1]}d, {p[2]:.0%}) {p[3][:90]}" for p in preds_made[:10]
    ) or "None made this week."

    resolved_str = "\n".join(
        f"• {'✓' if p[4]==1 else '✗'} {p[3][:80]} → {(p[5] or 'no outcome')[:60]}"
        for p in preds_resolved[:10]
    ) or "None resolved."

    try:
        from core.llm import LLM_INSTANCE
        LLM_INSTANCE.wait_for_ollama(timeout=8)
        synthesis = LLM_INSTANCE.complete(
            WEEK_SYNTHESIS_PROMPT.format(
                obs_summary=obs_summary[:4000],
                emotional_dist=emotional_dist,
                app_usage=app_usage_str,
                focus_blocks=focus_str,
                traits=traits_str,
                predictions_made=preds_made_str,
                predictions_resolved=resolved_str,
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
