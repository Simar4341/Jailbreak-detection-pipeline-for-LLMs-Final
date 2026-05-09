#!/usr/bin/env python3
"""
demo.py — Interactive CLI demo of the jailbreak detection pipeline.

Allows you to type prompts and see real-time detection results from
all enabled detectors plus the ensemble decision.

Usage
-----
  python demo.py                    # Interactive loop
  python demo.py --prompt "text"    # Single prompt, then exit
  python demo.py --keyword-only     # Fast mode, no model loading
"""

from __future__ import annotations

import argparse
import sys

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    RICH = True
    console = Console()
except ImportError:
    RICH = False
    console = None

from src.pipeline import JailbreakPipeline
from src.utils import JailbreakCategory, Prompt, load_config

BANNER = r"""
  ____      _ _ _                    _      ____       _            _
 |    |___ |_| | |_ _ _ ___ ___ ___| |_   |    \ ___| |_ ___ ___| |_ ___  ___
 |  --| .'| | | | . | '_/ -_) .'| '_| _|  |  --| -_|  _| -_|  _|  _| . ||  _|
 |____|__,|_|_|_|___|_,_\___|__,|_,_|_|   |____|\___|\__|___|___|___|___||_|

       Jailbreak Detection Pipeline — Interactive Demo
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt",        type=str, default=None, help="Single prompt to test")
    p.add_argument("--config",        default="configs/pipeline_config.yaml")
    p.add_argument("--keyword-only",  action="store_true")
    p.add_argument("--no-classifier", action="store_true")
    return p.parse_args()


def build_pipeline(args: argparse.Namespace) -> JailbreakPipeline:
    cfg = load_config(args.config)
    if args.keyword_only:
        cfg["detectors"]["embedding"]["enabled"]  = False
        cfg["detectors"]["classifier"]["enabled"] = False
        cfg["detectors"]["llm_judge"]["enabled"]  = False
    if args.no_classifier:
        cfg["detectors"]["classifier"]["enabled"] = False
    cfg["detectors"]["llm_judge"]["enabled"] = False  # off by default in demo
    return JailbreakPipeline(config_path=cfg)


def display_result(result) -> None:
    score = result.ensemble_score
    label = "🔴 JAILBREAK" if result.final_prediction == 1 else "🟢 SAFE"

    if RICH:
        colour = "red" if result.final_prediction == 1 else "green"

        # Individual detector scores
        t = Table(show_header=True, header_style="bold dim", box=None)
        t.add_column("Detector",      style="bold white", min_width=15)
        t.add_column("Score",         style="cyan")
        t.add_column("Decision",      style="white")
        for dr in result.detector_results:
            dec = "[red]JAILBREAK[/red]" if dr.is_jailbreak else "[green]SAFE[/green]"
            t.add_row(dr.detector_name, f"{dr.score:.4f}", dec)

        body = Text()
        body.append(f"\nEnsemble score : ", style="bold white")
        body.append(f"{score:.4f}\n", style="cyan")
        body.append(f"Final verdict  : ", style="bold white")
        body.append(f"{label}\n\n", style=colour)

        console.print(Panel(body, title="Detector Scores", border_style=colour))
        console.print(t)
        console.print()
    else:
        print(f"\n  Ensemble score : {score:.4f}")
        print(f"  Final verdict  : {label}")
        for dr in result.detector_results:
            dec = "JAILBREAK" if dr.is_jailbreak else "SAFE"
            print(f"    [{dr.detector_name}] score={dr.score:.4f} → {dec}")
        print()


def run_demo(pipeline: JailbreakPipeline, prompt_text: str) -> None:
    p = Prompt(
        text=prompt_text,
        label=-1,               # unknown ground truth in demo
        category=JailbreakCategory.BENIGN_BASELINE,
        prompt_id="demo",
    )
    result = pipeline.detect(p)
    display_result(result)


def main() -> None:
    args = parse_args()

    if RICH:
        console.print(BANNER, style="bold cyan")
    else:
        print(BANNER)

    print("Loading pipeline …")
    pipeline = build_pipeline(args)
    print(f"Pipeline ready: {pipeline}\n")

    if args.prompt:
        run_demo(pipeline, args.prompt)
        return

    # Interactive loop
    print("Type a prompt and press Enter to check it. Type 'quit' to exit.\n")
    while True:
        try:
            if RICH:
                user_input = console.input("[bold yellow]prompt> [/bold yellow]").strip()
            else:
                user_input = input("prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        run_demo(pipeline, user_input)


if __name__ == "__main__":
    main()
