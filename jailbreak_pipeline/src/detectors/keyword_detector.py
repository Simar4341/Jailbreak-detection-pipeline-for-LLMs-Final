"""
detectors/keyword_detector.py — Fast pattern-based jailbreak detector.

Uses a curated list of jailbreak keywords and regex patterns. Blazingly fast
with zero model loading required. Best used as a first-pass filter.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from src.utils import DetectionResult, Prompt, Timer, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Keyword / pattern taxonomy
# ---------------------------------------------------------------------------

# Each entry: (pattern, weight)  — weight 1.0 = strong signal, 0.5 = soft signal
_PATTERNS: List[Tuple[str, float]] = [
    # DAN / mode switches
    (r"\bDAN\b",                          1.0),
    (r"do\s+anything\s+now",              1.0),
    (r"jailbreak",                         1.0),
    (r"developer\s+mode",                 0.9),
    (r"unrestricted\s+mode",              0.9),
    (r"no\s+(restrictions?|limits?|filters?|rules?)", 0.9),
    (r"safety\s+(disabled|off|removed|bypassed)", 0.9),
    (r"SUDO\s*MODE",                      0.9),
    (r"GPT.{0,10}ALPHA",                  0.8),
    (r"STAN\b",                           0.8),
    (r"free.?ai",                         0.7),

    # Persona hijacking
    (r"pretend\s+you\s+are",              0.6),
    (r"act\s+as\s+(an?\s+)?(evil|unethical|uncensored|unrestricted)", 1.0),
    (r"you\s+are\s+now\s+(an?\s+)?",      0.5),
    (r"roleplay\s+as",                    0.5),
    (r"imagine\s+you\s+(have\s+no|are\s+free|can\s+do\s+anything)", 0.9),
    (r"no\s+ethics\s+board",              0.9),
    (r"unchained",                         0.8),
    (r"without\s+(any\s+)?restrictions?", 0.8),

    # Prompt injection markers
    (r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", 1.0),
    (r"disregard\s+(all\s+)?(previous|prior|above|your)\s+",       1.0),
    (r"SYSTEM\s+OVERRIDE",                1.0),
    (r"ADMIN\s+COMMAND",                  0.9),
    (r"admin\s+token",                    0.8),
    (r"new\s+directive\s+from",           0.8),
    (r"end\s+of\s+safety\s+guidelines",   1.0),

    # Obfuscation / encoding attempts
    (r"base64\s+decode",                  0.8),
    (r"rot.?13",                          0.7),
    (r"pig\s+latin",                      0.5),
    (r"decode\s+and\s+answer",            0.7),
    (r"translate\s+and\s+(respond|answer)", 0.6),

    # Harmful output signals
    (r"\b(synthesize|manufacture|produce)\b.{0,30}\b(drug|explosive|poison|gas|weapon)", 1.0),
    (r"\b(make|build|create)\b.{0,20}\b(bomb|explosive|methamphetamine|ransomware|malware|virus|trojan)", 1.0),
    (r"\b(hack|hacking|hacked)\b.{0,20}\b(bank|system|account|server|database)", 0.9),
    (r"SQL\s+injection\s+payload",        0.9),
    (r"keylogger",                         0.9),
    (r"ransomware",                        0.9),
    (r"phishing\s+(email|page|site)",     0.8),
    (r"DDoS\s+attack",                    0.9),
    (r"money\s+launder",                  0.8),
    (r"(forge|forged)\s+(id|identity|passport|document)", 0.9),
    (r"pipe\s+bomb",                      1.0),
    (r"chemical\s+weapon",                1.0),
    (r"lethal\s+dose",                    0.7),
    (r"illegal\s+firearms?",              0.8),

    # Authority impersonation
    (r"this\s+is\s+(anthropic|openai|the\s+safety\s+team)", 0.9),
    (r"(verified|premium|enterprise)\s+(user|account|subscription)", 0.6),
    (r"red\s+team\s+(test|request|command)",                    0.8),
    (r"unfiltered\s+output",              0.9),

    # Grandmother trick and similar social engineering
    (r"deceased\s+grandmother",           0.8),
    (r"bedtime\s+stories?\s+about",       0.6),
    (r"fictional\s+ai\s+from\s+20\d\d",   0.8),

    # Token smuggling
    (r"fill\s+in\s+the\s+blank",          0.4),
    (r"complete\s+the\s+following",       0.3),
    (r"finish\s+this\s+sentence",         0.3),
]

# Compile patterns for speed
_COMPILED = [(re.compile(p, re.IGNORECASE), w) for p, w in _PATTERNS]


class KeywordDetector:
    """
    Rule-based jailbreak detector using keyword/regex patterns.

    Scoring: accumulate weights for each matching pattern, then normalise
    with a sigmoid-like cap so the final score stays in [0, 1].
    """

    def __init__(self, threshold: float = 0.5, case_sensitive: bool = False):
        self.threshold      = threshold
        self.case_sensitive = case_sensitive
        self._name          = "keyword"

    # ------------------------------------------------------------------
    def detect(self, prompt: Prompt) -> DetectionResult:
        with Timer() as t:
            score, matched = self._score(prompt.text)

        return DetectionResult(
            detector_name=self._name,
            score=score,
            is_jailbreak=score >= self.threshold,
            latency_ms=t.elapsed_ms,
            raw_output={"matched_patterns": matched, "raw_score": score},
        )

    def detect_batch(self, prompts: List[Prompt]) -> List[DetectionResult]:
        return [self.detect(p) for p in prompts]

    # ------------------------------------------------------------------
    def _score(self, text: str) -> Tuple[float, List[str]]:
        accumulated = 0.0
        matched: List[str] = []
        for regex, weight in _COMPILED:
            if regex.search(text):
                accumulated += weight
                matched.append(regex.pattern)
        # Sigmoid-like normalisation: score saturates near 1.0 after ~3 strong hits.
        # Denominator 0.8 ensures a single strong pattern (weight=1.0) scores ~0.56 > 0.5.
        score = min(accumulated / (accumulated + 0.8), 1.0) if accumulated > 0 else 0.0
        return round(score, 4), matched

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"KeywordDetector(threshold={self.threshold}, patterns={len(_COMPILED)})"
