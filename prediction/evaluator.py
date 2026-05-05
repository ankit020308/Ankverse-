"""
Prediction evaluator — tracks accuracy trends over time, detects drift,
and generates a structured report used by the self-improvement loop.

This is the north star metric module. Everything in self_improvement/meta.py
that asks "am I getting better?" routes through here.
"""
import time
import sqlite3
from typing import Optional
from pathlib import Path

from core.config import CONFIG


class PredictionEvaluator:
    def __init__(self, db_path: Optional[str] = None):
        self._db = db_path or CONFIG.memory.db_path

    def _con(self) -> sqlite3.Connection:
        con = sqlite3.connect(self._db, check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    # ── core metrics ──────────────────────────────────────────────────────────

    def overall_accuracy(self) -> Optional[float]:
        con = self._con()
        row = con.execute(
            "SELECT AVG(accurate) FROM predictions WHERE accurate IS NOT NULL"
        ).fetchone()
        con.close()
        return row[0]

    def accuracy_by_horizon(self) -> dict[int, float]:
        con = self._con()
        rows = con.execute(
            "SELECT horizon_days, AVG(accurate), COUNT(*) "
            "FROM predictions WHERE accurate IS NOT NULL "
            "GROUP BY horizon_days"
        ).fetchall()
        con.close()
        return {int(r[0]): float(r[1]) for r in rows if r[2] >= 2}

    def accuracy_by_confidence_bucket(self) -> dict[str, dict]:
        """
        How well-calibrated are the confidence scores?
        Returns accuracy per confidence bucket: low (<0.4), mid (0.4-0.7), high (>0.7)
        """
        con = self._con()
        rows = con.execute(
            "SELECT confidence, accurate FROM predictions WHERE accurate IS NOT NULL"
        ).fetchall()
        con.close()

        buckets: dict[str, list[int]] = {"low": [], "mid": [], "high": []}
        for conf, acc in rows:
            if conf < 0.4:
                buckets["low"].append(int(acc))
            elif conf < 0.7:
                buckets["mid"].append(int(acc))
            else:
                buckets["high"].append(int(acc))

        result = {}
        for name, vals in buckets.items():
            if vals:
                result[name] = {
                    "accuracy": round(sum(vals) / len(vals), 3),
                    "count": len(vals),
                    "calibrated": None,
                }
                # calibration: for "high" confidence, expect accuracy > 0.7
                expected = {"low": 0.4, "mid": 0.55, "high": 0.7}[name]
                result[name]["calibrated"] = result[name]["accuracy"] >= expected
        return result

    # ── trend analysis ────────────────────────────────────────────────────────

    def accuracy_trend(self, window: int = 10) -> Optional[float]:
        """
        Returns the slope of accuracy over the last `window` resolved predictions.
        Positive = improving. Negative = degrading. None if insufficient data.
        """
        con = self._con()
        rows = con.execute(
            "SELECT accurate FROM predictions WHERE accurate IS NOT NULL "
            "ORDER BY created_at DESC LIMIT ?",
            (window,),
        ).fetchall()
        con.close()

        if len(rows) < 4:
            return None

        vals = [int(r[0]) for r in reversed(rows)]
        n = len(vals)
        mean_x = (n - 1) / 2.0
        mean_y = sum(vals) / n
        num = sum((i - mean_x) * (v - mean_y) for i, v in enumerate(vals))
        den = sum((i - mean_x) ** 2 for i in range(n))
        return num / den if den != 0 else 0.0

    def rolling_accuracy(self, last_n: int = 20) -> Optional[float]:
        con = self._con()
        row = con.execute(
            "SELECT AVG(accurate) FROM ("
            "  SELECT accurate FROM predictions WHERE accurate IS NOT NULL "
            "  ORDER BY created_at DESC LIMIT ?"
            ")",
            (last_n,),
        ).fetchone()
        con.close()
        return row[0]

    # ── stale prediction detection ────────────────────────────────────────────

    def stale_predictions(self, grace_days: float = 1.5) -> list[dict]:
        """
        Returns predictions whose horizon has passed but are still unresolved.
        These should be auto-resolved or surfaced to the user.
        """
        now = time.time()
        con = self._con()
        rows = con.execute(
            "SELECT id, created_at, horizon_days, confidence, content "
            "FROM predictions WHERE outcome IS NULL"
        ).fetchall()
        con.close()

        stale = []
        for pid, created_at, horizon_days, conf, content in rows:
            deadline = created_at + (horizon_days + grace_days) * 86400
            if now > deadline:
                overdue_days = (now - deadline) / 86400
                stale.append({
                    "id": pid,
                    "content": content,
                    "horizon_days": horizon_days,
                    "confidence": conf,
                    "overdue_days": round(overdue_days, 1),
                })
        stale.sort(key=lambda x: -x["overdue_days"])
        return stale

    # ── full report ───────────────────────────────────────────────────────────

    def report(self) -> dict:
        overall = self.overall_accuracy()
        rolling = self.rolling_accuracy(20)
        trend = self.accuracy_trend(10)
        by_horizon = self.accuracy_by_horizon()
        calibration = self.accuracy_by_confidence_bucket()
        stale = self.stale_predictions()

        trend_label = "improving" if (trend or 0) > 0.01 else (
            "degrading" if (trend or 0) < -0.01 else "flat"
        )

        con = self._con()
        total_resolved = con.execute(
            "SELECT COUNT(*) FROM predictions WHERE accurate IS NOT NULL"
        ).fetchone()[0]
        total_all = con.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]
        con.close()

        return {
            "overall_accuracy": overall,
            "rolling_accuracy_last20": rolling,
            "trend": trend,
            "trend_label": trend_label,
            "by_horizon": by_horizon,
            "calibration": calibration,
            "stale_count": len(stale),
            "stale": stale[:5],
            "total_resolved": total_resolved,
            "total_predictions": total_all,
            "summary": (
                f"{total_resolved}/{total_all} resolved, "
                f"accuracy={f'{overall:.1%}' if overall else 'N/A'}, "
                f"trend={trend_label}"
            ),
        }

    def auto_resolve_stale(self, episodic_mem) -> int:
        """
        Mark stale predictions as 'expired' with accurate=False.
        Returns count of predictions resolved.
        """
        stale = self.stale_predictions(grace_days=2.0)
        count = 0
        for s in stale:
            episodic_mem.resolve_prediction(
                s["id"],
                outcome="expired — horizon passed without resolution",
                accurate=False,
            )
            count += 1
        return count
