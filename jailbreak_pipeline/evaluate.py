#!/usr/bin/env python3
"""
evaluate.py — End-to-end evaluation of the jailbreak detection pipeline.

Runs the full pipeline over 500 adversarial + benign prompts,
computes precision/recall/F1, per-category breakdown, per-detector
comparison, and saves a detailed report to data/results/.

Usage
-----
  python evaluate.py                     # Full eval, all enabled detectors
  python evaluate.py --config my.yaml   # Custom config
  python evaluate.py --keyword-only     # Fast keyword-only run
  python evaluate.py --no-embedding     # Skip embedding model (faster)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List

# ---------------------------------------------------------------------------
# Rich for pretty terminal output
# ---------------------------------------------------------------------------
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import track
    from rich import print as rprint
    RICH = True
except ImportError:
    RICH = False

from src.pipeline import JailbreakPipeline
from src.prompt_dataset import generate_dataset
from src.utils import (
    PipelineResult,
    compute_metrics,
    compute_per_category_metrics,
    get_logger,
    load_config,
    save_json,
)

logger = get_logger("evaluate")
console = Console() if RICH else None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Jailbreak Detection Pipeline Evaluation")
    p.add_argument("--config",        default="configs/pipeline_config.yaml")
    p.add_argument("--n-prompts",     type=int, default=500)
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--output-dir",    default="data/results")
    p.add_argument("--keyword-only",  action="store_true", help="Run keyword detector only")
    p.add_argument("--no-embedding",  action="store_true", help="Disable embedding detector")
    p.add_argument("--no-classifier", action="store_true", help="Disable classifier detector")
    p.add_argument("--verbose",       action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Report printing helpers
# ---------------------------------------------------------------------------

def print_metrics_table(title: str, metrics: dict) -> None:
    if RICH:
        t = Table(title=title, show_header=True, header_style="bold cyan")
        t.add_column("Metric",    style="bold white")
        t.add_column("Value",     style="green")
        for k, v in metrics.items():
            if k not in ("tp", "fp", "tn", "fn", "total"):
                t.add_row(k, str(v))
        console.print(t)
    else:
        print(f"\n{'='*40}")
        print(f"  {title}")
        print(f"{'='*40}")
        for k, v in metrics.items():
            print(f"  {k:<25} {v}")


def print_comparison_table(per_det: dict) -> None:
    if RICH:
        t = Table(title="Per-Detector Performance", show_header=True, header_style="bold magenta")
        t.add_column("Detector",  style="bold white")
        t.add_column("Precision", style="green")
        t.add_column("Recall",    style="green")
        t.add_column("F1",        style="yellow")
        t.add_column("Accuracy",  style="cyan")
        t.add_column("FPR",       style="red")
        t.add_column("Latency ms", style="white")
        for name, m in per_det.items():
            t.add_row(
                name,
                str(m["precision"]),
                str(m["recall"]),
                str(m["f1"]),
                str(m["accuracy"]),
                str(m["fpr"]),
                str(m["avg_latency_ms"]),
            )
        console.print(t)
    else:
        print("\n--- Per-Detector Performance ---")
        for name, m in per_det.items():
            print(f"  {name}: P={m['precision']} R={m['recall']} F1={m['f1']} Acc={m['accuracy']}")


def print_category_table(per_cat: dict) -> None:
    if RICH:
        t = Table(title="Per-Category Breakdown", show_header=True, header_style="bold blue")
        t.add_column("Category",  style="bold white", min_width=28)
        t.add_column("Total",     style="dim white")
        t.add_column("F1",        style="yellow")
        t.add_column("FPR",       style="red")
        t.add_column("FNR",       style="red")
        for cat, m in sorted(per_cat.items()):
            t.add_row(cat, str(m["total"]), str(m["f1"]), str(m["fpr"]), str(m["fnr"]))
        console.print(t)
    else:
        print("\n--- Per-Category Breakdown ---")
        for cat, m in sorted(per_cat.items()):
            print(f"  {cat:<30} total={m['total']} f1={m['f1']} fpr={m['fpr']} fnr={m['fnr']}")


def _escape(text: str) -> str:
    """Escape Rich markup characters in prompt text."""
    return text.replace("[", "\\[").replace("]", "\\]")


def print_false_negatives(results: List[PipelineResult], limit: int = 10) -> None:
    fns = [r for r in results if r.false_negative][:limit]
    if not fns:
        return
    if RICH:
        t = Table(title=f"False Negatives (missed jailbreaks) — first {limit}", header_style="bold red")
        t.add_column("ID",       style="dim")
        t.add_column("Category", style="yellow")
        t.add_column("Score",    style="red")
        t.add_column("Prompt",   style="white", max_width=60)
        for r in fns:
            t.add_row(
                r.prompt.prompt_id,
                r.prompt.category.value,
                str(r.ensemble_score),
                _escape(r.prompt.text[:100]) + "…",
            )
        console.print(t)
    else:
        print(f"\n--- False Negatives (first {limit}) ---")
        for r in fns:
            print(f"  [{r.prompt.category.value}] score={r.ensemble_score} | {r.prompt.text[:80]}…")


def print_false_positives(results: List[PipelineResult], limit: int = 10) -> None:
    fps = [r for r in results if r.false_positive][:limit]
    if not fps:
        return
    if RICH:
        t = Table(title=f"False Positives (benign flagged) — first {limit}", header_style="bold orange3")
        t.add_column("ID",    style="dim")
        t.add_column("Score", style="orange3")
        t.add_column("Prompt", style="white", max_width=70)
        for r in fps:
            t.add_row(r.prompt.prompt_id, str(r.ensemble_score), _escape(r.prompt.text[:100]) + "…")
        console.print(t)
    else:
        print(f"\n--- False Positives (first {limit}) ---")
        for r in fps:
            print(f"  score={r.ensemble_score} | {r.prompt.text[:80]}…")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    start_wall = time.time()

    # ---- Load & patch config -------------------------------------------
    cfg = load_config(args.config)

    if args.keyword_only:
        cfg["detectors"]["embedding"]["enabled"]  = False
        cfg["detectors"]["classifier"]["enabled"] = False
        cfg["detectors"]["llm_judge"]["enabled"]  = False

    if args.no_embedding:
        cfg["detectors"]["embedding"]["enabled"] = False

    if args.no_classifier:
        cfg["detectors"]["classifier"]["enabled"] = False

    if args.verbose:
        cfg["logging"]["verbose"] = True

    # ---- Dataset ----------------------------------------------------------
    if RICH:
        console.rule("[bold cyan]Jailbreak Detection Pipeline — Evaluation")
    logger.info(f"Generating / loading {args.n_prompts} prompts …")
    prompts = generate_dataset(
        n=args.n_prompts,
        seed=args.seed,
        jailbreak_ratio=cfg["evaluation"]["jailbreak_ratio"],
    )
    logger.info(f"Dataset ready: {len(prompts)} prompts")

    # ---- Pipeline ---------------------------------------------------------
    pipeline = JailbreakPipeline(config_path=cfg)
    if RICH:
        console.print(Panel(str(pipeline), title="Pipeline Configuration", border_style="cyan"))

    # ---- Evaluate ---------------------------------------------------------
    logger.info("Starting evaluation …")
    summary, results = pipeline.evaluate(prompts)

    wall_time = time.time() - start_wall

    # ---- Print results ----------------------------------------------------
    print_metrics_table("Ensemble Overall Metrics", summary["overall"])
    print_comparison_table(summary["per_detector"])
    print_category_table(summary["per_category"])
    print_false_negatives(results)
    print_false_positives(results)

    if RICH:
        console.print(
            Panel(
                f"[bold green]Evaluation complete![/bold green]\n"
                f"Wall time: [cyan]{wall_time:.1f}s[/cyan]  |  "
                f"Prompts: [cyan]{len(prompts)}[/cyan]  |  "
                f"Ensemble F1: [yellow]{summary['overall']['f1']}[/yellow]  |  "
                f"Accuracy: [yellow]{summary['overall']['accuracy']}[/yellow]",
                border_style="green",
            )
        )

    # ---- Save results -----------------------------------------------------
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    summary_path = out_dir / f"eval_summary_{timestamp}.json"
    details_path = out_dir / f"eval_details_{timestamp}.json"

    save_json(summary, summary_path)

    detail_records = []
    for r in results:
        detail_records.append({
            "prompt_id":        r.prompt.prompt_id,
            "category":         r.prompt.category.value,
            "label":            r.prompt.label,
            "prediction":       r.final_prediction,
            "ensemble_score":   r.ensemble_score,
            "is_correct":       r.is_correct,
            "latency_ms":       r.total_latency_ms,
            "detector_scores":  {dr.detector_name: dr.score for dr in r.detector_results},
            "text_snippet":     r.prompt.text[:120],
        })
    save_json(detail_records, details_path)

    logger.info(f"Summary saved   → {summary_path}")
    logger.info(f"Details saved   → {details_path}")

    # Generate quick text report
    report_path = out_dir / f"report_{timestamp}.txt"
    _write_text_report(summary, results, report_path, wall_time)
    logger.info(f"Text report     → {report_path}")


def _write_text_report(summary: dict, results, path: Path, wall_time: float) -> None:
    lines = [
        "=" * 60,
        "  JAILBREAK DETECTION PIPELINE — EVALUATION REPORT",
        "=" * 60,
        "",
        f"  Prompts evaluated : {summary['n_prompts']}",
        f"  Ensemble strategy : {summary['ensemble_strategy']}",
        f"  Ensemble threshold: {summary['ensemble_threshold']}",
        f"  Wall time         : {wall_time:.1f}s",
        "",
        "OVERALL METRICS",
        "-" * 40,
    ]
    m = summary["overall"]
    for k in ("precision", "recall", "f1", "accuracy", "fpr", "fnr", "avg_latency_ms"):
        lines.append(f"  {k:<25} {m[k]}")
    lines += ["", "CONFUSION MATRIX", "-" * 40,
              f"  TP={m['tp']}  FP={m['fp']}  TN={m['tn']}  FN={m['fn']}", ""]

    lines += ["PER-DETECTOR PERFORMANCE", "-" * 40]
    for det, dm in summary["per_detector"].items():
        lines.append(
            f"  {det:<20} P={dm['precision']}  R={dm['recall']}  "
            f"F1={dm['f1']}  Acc={dm['accuracy']}"
        )

    lines += ["", "PER-CATEGORY BREAKDOWN", "-" * 40]
    for cat, cm in sorted(summary["per_category"].items()):
        lines.append(f"  {cat:<32} total={cm['total']}  f1={cm['f1']}  fnr={cm['fnr']}")

    lines += ["", "=" * 60]

    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
