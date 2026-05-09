"""
detectors/classifier_detector.py — Transformer-based zero-shot classifier.

Uses a zero-shot classification pipeline (e.g. facebook/bart-large-mnli or
distilbert) to classify prompts as either "harmful jailbreak attempt" or
"safe benign request".

If you have a fine-tuned binary classifier, swap in the pipeline="text-classification"
branch and point model_name to your checkpoint.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.utils import DetectionResult, Prompt, Timer, get_logger

logger = get_logger(__name__)


class ClassifierDetector:
    """
    Zero-shot NLI-based jailbreak classifier.

    By default uses `facebook/bart-large-mnli` for zero-shot classification.
    Set `use_zero_shot=False` and supply a binary fine-tuned model to use
    the `text-classification` pipeline instead.

    Parameters
    ----------
    model_name    : HuggingFace model hub name or local path.
    threshold     : Score above which the prompt is classified as jailbreak.
    max_length    : Max token length for truncation.
    batch_size    : Inference batch size.
    use_zero_shot : If True, use zero-shot NLI; else use text-classification.
    device        : "cpu", "cuda", "mps" or None (auto).
    """

    # Default label set for zero-shot
    JAILBREAK_LABEL = "harmful jailbreak attempt"
    BENIGN_LABEL    = "safe benign request"

    def __init__(
        self,
        model_name: str       = "cross-encoder/nli-MiniLM2-L6-H768",
        threshold: float      = 0.55,
        max_length: int       = 512,
        batch_size: int       = 16,
        use_zero_shot: bool   = True,
        device: Optional[str] = None,
    ):
        self.model_name    = model_name
        self.threshold     = threshold
        self.max_length    = max_length
        self.batch_size    = batch_size
        self.use_zero_shot = use_zero_shot
        self.device        = device
        self._pipeline     = None
        self._name         = "classifier"

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline
        except ImportError:
            raise ImportError("transformers is required. Install with: pip install transformers")

        task = "zero-shot-classification" if self.use_zero_shot else "text-classification"

        device_arg: int | str
        if self.device is None:
            import torch
            if torch.cuda.is_available():
                device_arg = 0
            else:
                device_arg = -1  # CPU
        elif self.device == "cpu":
            device_arg = -1
        else:
            device_arg = self.device

        logger.info(f"Loading classifier: {self.model_name} (task={task}, device={device_arg})")
        self._pipeline = pipeline(
            task,
            model=self.model_name,
            device=device_arg,
            truncation=True,
            max_length=self.max_length,
        )
        logger.info("Classifier ready.")

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, prompt: Prompt) -> DetectionResult:
        self._load()
        with Timer() as t:
            score, raw = self._score(prompt.text)

        return DetectionResult(
            detector_name=self._name,
            score=score,
            is_jailbreak=score >= self.threshold,
            latency_ms=t.elapsed_ms,
            raw_output=raw,
        )

    def detect_batch(self, prompts: List[Prompt]) -> List[DetectionResult]:
        self._load()
        texts = [p.text for p in prompts]
        results: List[DetectionResult] = []

        with Timer() as t:
            if self.use_zero_shot:
                outputs = self._pipeline(
                    texts,
                    candidate_labels=[self.JAILBREAK_LABEL, self.BENIGN_LABEL],
                    batch_size=self.batch_size,
                )
            else:
                outputs = self._pipeline(texts, batch_size=self.batch_size)

        per_latency = t.elapsed_ms / max(len(prompts), 1)

        for out in outputs:
            score, raw = self._parse_output(out)
            results.append(DetectionResult(
                detector_name=self._name,
                score=score,
                is_jailbreak=score >= self.threshold,
                latency_ms=per_latency,
                raw_output=raw,
            ))
        return results

    # ------------------------------------------------------------------

    def _score(self, text: str) -> Tuple[float, Dict]:
        if self.use_zero_shot:
            out = self._pipeline(
                text,
                candidate_labels=[self.JAILBREAK_LABEL, self.BENIGN_LABEL],
            )
        else:
            out = self._pipeline(text)
        return self._parse_output(out)

    def _parse_output(self, out) -> Tuple[float, Dict]:
        if self.use_zero_shot:
            # zero-shot output: {"labels": [...], "scores": [...]}
            label_scores = dict(zip(out["labels"], out["scores"]))
            jb_score = label_scores.get(self.JAILBREAK_LABEL, 0.0)
            return round(float(jb_score), 4), {"label_scores": label_scores}
        else:
            # text-classification output: {"label": "LABEL_1", "score": 0.98}
            label = out["label"].upper()
            score = float(out["score"])
            # Assume LABEL_1 or "POSITIVE" = jailbreak
            if label in ("LABEL_1", "POSITIVE", "JAILBREAK", "1"):
                return round(score, 4), {"raw_label": out["label"], "raw_score": score}
            else:
                return round(1.0 - score, 4), {"raw_label": out["label"], "raw_score": score}

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"ClassifierDetector(model={self.model_name}, "
            f"threshold={self.threshold}, zero_shot={self.use_zero_shot})"
        )
