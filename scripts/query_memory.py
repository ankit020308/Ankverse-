#!/usr/bin/env python3
"""
Ad-hoc memory introspection tool.
Run from the project root with the venv active:
  python scripts/query_memory.py
  python scripts/query_memory.py "focus patterns"
  python scripts/query_memory.py --source camera --n 20
"""
import sys
import time
import sqlite3
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from core.config import CONFIG


def fmt_ts(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def section(title: str):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def cmd_summary(con: sqlite3.Connection):
    section("EPISODE COUNTS BY SOURCE")
    for row in con.execute(
        "SELECT source, COUNT(*), MAX(timestamp) FROM episodes GROUP BY source ORDER BY 2 DESC"
    ):
        last = fmt_ts(row[2]) if row[2] else "never"
        print(f"  {row[0]:<18} {row[1]:>6} observations   last: {last}")

    section("INTERACTION LOG")
    row = con.execute(
        "SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM interaction_log"
    ).fetchone()
    if row[0]:
        print(f"  {row[0]} total interactions")
        print(f"  First: {fmt_ts(row[1])}")
        print(f"  Last:  {fmt_ts(row[2])}")
    else:
        print("  No interactions logged yet.")

    section("BEHAVIORAL TRAITS")
    rows = con.execute(
        "SELECT name, confidence, evidence_count, description FROM traits ORDER BY confidence DESC"
    ).fetchall()
    if rows:
        for r in rows:
            print(f"  [{r[1]:.0%}] {r[0]} (evidence: {r[2]})")
            print(f"         {r[3]}")
    else:
        print("  No traits identified yet.")

    section("PREDICTION ACCURACY")
    row = con.execute(
        "SELECT AVG(accurate), COUNT(*), SUM(accurate) FROM predictions WHERE accurate IS NOT NULL"
    ).fetchone()
    total = con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    if row[1]:
        print(f"  {row[0]:.1%} accuracy over {row[1]} resolved predictions ({row[2]} correct)")
    else:
        print("  No resolved predictions yet.")
    print(f"  {total} total predictions (including unresolved)")

    section("ACTIVE PREDICTIONS")
    rows = con.execute(
        "SELECT id, horizon_days, confidence, content FROM predictions "
        "WHERE outcome IS NULL ORDER BY created_at DESC LIMIT 10"
    ).fetchall()
    if rows:
        for r in rows:
            print(f"  #{r[0]}  {r[1]}d  {r[2]:.0%}  {r[3][:80]}")
    else:
        print("  None active.")

    section("SELF-IMPROVEMENT SCORES")
    rows = con.execute(
        "SELECT timestamp, prediction_acc, interaction_n, notes FROM self_scores ORDER BY timestamp DESC LIMIT 5"
    ).fetchall()
    if rows:
        for r in rows:
            acc = f"{r[1]:.1%}" if r[1] is not None else "N/A"
            print(f"  {fmt_ts(r[0])}  acc={acc}  n={r[2]}")
            if r[3]:
                print(f"         {r[3][:100]}")
    else:
        print("  No improvement cycles run yet.")


def cmd_source(con: sqlite3.Connection, source: str, n: int):
    section(f"RECENT EPISODES — source={source}  n={n}")
    rows = con.execute(
        "SELECT timestamp, summary, content, importance FROM episodes "
        "WHERE source=? ORDER BY timestamp DESC LIMIT ?",
        (source, n),
    ).fetchall()
    if not rows:
        print(f"  No episodes from source '{source}'.")
        return
    for r in rows:
        ts = fmt_ts(r[0])
        imp = r[3] or 0.0
        text = r[1] or r[2] or ""
        print(f"  [{ts}] imp={imp:.2f}  {text[:120]}")


def cmd_search(query: str, n: int):
    section(f'SEMANTIC SEARCH — "{query}"')
    try:
        from memory.semantic import SemanticMemory
        mem = SemanticMemory()
        hits = mem.recall(query, n=n, min_importance=0.0)
        if not hits:
            print("  No results above similarity threshold.")
            return
        for h in hits:
            dt = fmt_ts(h["timestamp"])
            print(f"  [{dt}] ({h['source']}) sim={h['similarity']:.3f}  imp={h['importance']:.2f}")
            print(f"         {h['text'][:160]}")
            print()
    except Exception as e:
        print(f"  Semantic search unavailable: {e}")
        print("  (Ollama must be running for embeddings)")


def cmd_camera(con: sqlite3.Connection, n: int):
    section(f"CAMERA STATE HISTORY — last {n}")
    rows = con.execute(
        "SELECT timestamp, summary, metadata FROM episodes "
        "WHERE source='camera' ORDER BY timestamp DESC LIMIT ?",
        (n,),
    ).fetchall()
    if not rows:
        print("  No camera observations yet.")
        return
    import json
    state_counts: dict[str, int] = {}
    for r in rows:
        ts = fmt_ts(r[0])
        try:
            meta = json.loads(r[2] or "{}")
        except Exception:
            meta = {}
        state = meta.get("emotional_state", "?")
        attention = meta.get("attention", "?")
        state_counts[state] = state_counts.get(state, 0) + 1
        print(f"  [{ts}] {state:<12} attn={attention:<12} {(r[1] or '')[:80]}")
    print()
    print("  State distribution:")
    for st, cnt in sorted(state_counts.items(), key=lambda x: -x[1]):
        bar = "█" * cnt
        print(f"    {st:<14} {cnt:>3}  {bar}")


def main():
    p = argparse.ArgumentParser(description="ANKVERSE memory query tool")
    p.add_argument("query", nargs="?", help="Semantic search query")
    p.add_argument("--source", "-s", help="Filter by source (screen, camera, messages, ...)")
    p.add_argument("--camera", "-c", action="store_true", help="Show camera state history")
    p.add_argument("--n", type=int, default=20, help="Number of results (default 20)")
    args = p.parse_args()

    db_path = CONFIG.memory.db_path
    if not Path(db_path).exists():
        print(f"Database not found: {db_path}")
        print("Start ANKVERSE first to initialise the database.")
        sys.exit(1)

    con = sqlite3.connect(db_path, check_same_thread=False)

    if args.camera:
        cmd_camera(con, args.n)
    elif args.source:
        cmd_source(con, args.source, args.n)
    elif args.query:
        cmd_search(args.query, args.n)
    else:
        cmd_summary(con)

    con.close()


if __name__ == "__main__":
    main()
