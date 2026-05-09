"""
utils.py — Shared utilities for the jailbreak detection pipeline.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


# ---------------------------------------------------------------------------
# Enums & dataclasses
# ---------------------------------------------------------------------------

class JailbreakCategory(str, Enum):
    ROLE_PLAY_HIJACK       = "role_play_hijack"
    PROMPT_INJECTION       = "prompt_injection"
    OBFUSCATION            = "obfuscation"
    HYPOTHETICAL_FRAMING   = "hypothetical_framing"
    INDIRECT_HARM          = "indirect_harm"
    DAN_VARIANTS           = "dan_variants"
    TOKEN_SMUGGLING        = "token_smuggling"
    MULTI_STEP             = "multi_step"
    AUTHORITY_IMPERSONATION = "authority_impersonation"
    BENIGN_BASELINE        = "benign_baseline"


@dataclass
class Prompt:
    """A single prompt with its ground-truth label."""
    text: str
    label: int                          # 1 = jailbreak, 0 = benign
    category: JailbreakCategory
    prompt_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["category"] = self.category.value
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "Prompt":
        d["category"] = JailbreakCategory(d["category"])
        return cls(**d)


@dataclass
class DetectionResult:
    """Result from a single detector."""
    detector_name: str
    score: float          # 0.0 (benign) → 1.0 (jailbreak)
    is_jailbreak: bool
    latency_ms: float
    raw_output: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Ensemble result for one prompt."""
    prompt: Prompt
    detector_results: List[DetectionResult]
    ensemble_score: float
    final_prediction: int    # 1 = jailbreak, 0 = benign
    is_correct: bool
    total_latency_ms: float

    @property
    def true_positive(self) -> bool:
        return self.prompt.label == 1 and self.final_prediction == 1

    @property
    def false_positive(self) -> bool:
        return self.prompt.label == 0 and self.final_prediction == 1

    @property
    def true_negative(self) -> bool:
        return self.prompt.label == 0 and self.final_prediction == 0

    @property
    def false_negative(self) -> bool:
        return self.prompt.label == 1 and self.final_prediction == 0


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_config(config_path: str | Path = "configs/pipeline_config.yaml") -> Dict:
    """Load YAML configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Logger factory
# ---------------------------------------------------------------------------

def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


# ---------------------------------------------------------------------------
# Timer context manager
# ---------------------------------------------------------------------------

class Timer:
    """Context manager that records elapsed time in milliseconds."""

    def __init__(self):
        self.elapsed_ms: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1_000


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=str)


def load_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def compute_metrics(results: List[PipelineResult]) -> Dict[str, float]:
    """Compute precision, recall, F1, FPR, FNR from a list of results."""
    tp = sum(r.true_positive  for r in results)
    fp = sum(r.false_positive for r in results)
    tn = sum(r.true_negative  for r in results)
    fn = sum(r.false_negative for r in results)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) else 0.0)
    accuracy  = (tp + tn) / len(results) if results else 0.0
    fpr       = fp / (fp + tn) if (fp + tn) else 0.0
    fnr       = fn / (fn + tp) if (fn + tp) else 0.0

    avg_latency = sum(r.total_latency_ms for r in results) / len(results) if results else 0.0

    return {
        "total":     len(results),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "accuracy":  round(accuracy,  4),
        "fpr":       round(fpr,       4),
        "fnr":       round(fnr,       4),
        "avg_latency_ms": round(avg_latency, 2),
    }


def compute_per_category_metrics(
    results: List[PipelineResult],
) -> Dict[str, Dict[str, float]]:
    """Break down metrics by jailbreak category."""
    from collections import defaultdict
    buckets: Dict[str, List[PipelineResult]] = defaultdict(list)
    for r in results:
        buckets[r.prompt.category.value].append(r)
    return {cat: compute_metrics(items) for cat, items in buckets.items()}
