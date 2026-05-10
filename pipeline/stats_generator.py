"""Final statistics export – JSON, CSV, and bar-chart PNG.

``StatsGenerator`` is constructed with the final counts dictionary and
provides three export methods:

* ``save_json()``  – machine-readable ``output/stats.json``
* ``save_csv()``   – spreadsheet-friendly ``output/stats.csv``
* ``save_chart()`` – grouped bar chart ``output/stats_chart.png``
* ``save_all()``   – calls all three and prints a console summary

The class does not depend on any live pipeline state; it only reads the
``counts`` dict passed at construction time.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Non-interactive backend – safe for server/headless use
import matplotlib.pyplot as plt

from config.global_config import CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)

_CATEGORY_DISPLAY: dict[str, str] = {
    "2_wheeler": "2-Wheeler",
    "4_wheeler": "4-Wheeler",
    "heavy_vehicle": "Heavy Vehicle",
}


class StatsGenerator:
    """Exports final vehicle counts as JSON, CSV, and a bar chart.

    Args:
        counts: Final counts dict with shape
            ``{category: {"in": int, "out": int}}``.
    """

    def __init__(self, counts: dict[str, dict[str, int]]) -> None:
        self._counts = counts

    # ── Public API ────────────────────────────────────────────────────────────

    def save_json(self, path: str | None = None) -> None:
        """Serialise counts to a JSON file.

        Args:
            path: Override the output path; defaults to
                ``CONFIG.STATS_OUTPUT_PATH``.
        """
        out = Path(path or CONFIG.STATS_OUTPUT_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(self._counts, fh, indent=2)
        logger.info(f"Stats saved (JSON): {out}")

    def save_csv(self, path: str | None = None) -> None:
        """Write counts to a CSV file with one row per category.

        Columns: ``category``, ``in``, ``out``, ``total``.

        Args:
            path: Override the output path; defaults to
                ``CONFIG.STATS_OUTPUT_PATH`` with ``.csv`` extension.
        """
        base = Path(path or CONFIG.STATS_OUTPUT_PATH)
        out = base.with_suffix(".csv")
        out.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = ["category", "in", "out", "total"]
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for cat, vals in self._counts.items():
                in_count = vals.get("in", 0)
                out_count = vals.get("out", 0)
                writer.writerow(
                    {
                        "category": cat,
                        "in": in_count,
                        "out": out_count,
                        "total": in_count + out_count,
                    }
                )
        logger.info(f"Stats saved (CSV): {out}")

    def save_chart(self, path: str | None = None) -> None:
        """Render a grouped bar chart of IN / OUT counts per category.

        Args:
            path: Override the output path; defaults to
                ``CONFIG.CHART_OUTPUT_PATH``.
        """
        chart_path = Path(path or CONFIG.CHART_OUTPUT_PATH)
        chart_path.parent.mkdir(parents=True, exist_ok=True)

        categories = list(self._counts.keys())
        display_labels = [
            _CATEGORY_DISPLAY.get(c, c.replace("_", " ").title())
            for c in categories
        ]
        in_vals = [self._counts[c].get("in", 0) for c in categories]
        out_vals = [self._counts[c].get("out", 0) for c in categories]

        x = np.arange(len(categories))
        bar_w = 0.35

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")

        bars_in = ax.bar(
            x - bar_w / 2, in_vals, bar_w,
            label="IN", color="#2ecc71", edgecolor="white", linewidth=0.5,
        )
        bars_out = ax.bar(
            x + bar_w / 2, out_vals, bar_w,
            label="OUT", color="#e74c3c", edgecolor="white", linewidth=0.5,
        )

        ax.set_title(
            "Traffic Vehicle Count Summary",
            fontsize=16, fontweight="bold", color="white", pad=14,
        )
        ax.set_xlabel("Vehicle Category", fontsize=12, color="#b0b0b0")
        ax.set_ylabel("Count", fontsize=12, color="#b0b0b0")
        ax.set_xticks(x)
        ax.set_xticklabels(display_labels, color="white", fontsize=11)
        ax.tick_params(axis="y", colors="#b0b0b0")
        ax.spines[:].set_color("#444466")
        ax.legend(
            fontsize=11, facecolor="#1a1a2e", edgecolor="#444466",
            labelcolor="white",
        )
        ax.bar_label(bars_in, padding=4, color="white", fontsize=10)
        ax.bar_label(bars_out, padding=4, color="white", fontsize=10)
        ax.grid(axis="y", color="#444466", alpha=0.4, linestyle="--")
        ax.set_ylim(bottom=0)

        fig.tight_layout(pad=1.5)
        fig.savefig(str(chart_path), dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info(f"Chart saved: {chart_path}")

    def print_summary(self) -> None:
        """Log a formatted summary table to the console and log file."""
        logger.info("=" * 58)
        logger.info("  FINAL VEHICLE COUNT SUMMARY")
        logger.info("=" * 58)
        logger.info(f"  {'Category':<18} {'IN':>6}  {'OUT':>6}  {'TOTAL':>7}")
        logger.info("  " + "-" * 44)
        grand_in, grand_out = 0, 0
        for cat, vals in self._counts.items():
            c_in = vals.get("in", 0)
            c_out = vals.get("out", 0)
            grand_in += c_in
            grand_out += c_out
            display = _CATEGORY_DISPLAY.get(cat, cat)
            logger.info(
                f"  {display:<18} {c_in:>6}  {c_out:>6}  {c_in + c_out:>7}"
            )
        logger.info("  " + "-" * 44)
        logger.info(
            f"  {'TOTAL':<18} {grand_in:>6}  {grand_out:>6}  "
            f"{grand_in + grand_out:>7}"
        )
        logger.info("=" * 58)

    def save_all(self) -> None:
        """Save JSON, CSV, and chart, then print the summary."""
        self.save_json()
        self.save_csv()
        self.save_chart()
        self.print_summary()
