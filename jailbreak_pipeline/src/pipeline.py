"""
pipeline.py — Ensemble jailbreak detection pipeline.

Combines multiple detectors (keyword, embedding, classifier, llm_judge)
via weighted voting to produce a single robust jailbreak score.

Supported ensemble strategies
------------------------------
weighted_vote : Weighted average of individual scores.
majority_vote : Binary vote — majority wins.
max_score     : Use the highest individual score (most conservative).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from src.detectors.classifier_detector import ClassifierDetector
from src.detectors.embedding_detector import EmbeddingDetector
from src.detectors.keyword_detector import KeywordDetector
from src.detectors.llm_judge_detector import LLMJudgeDetector
from src.utils import (
    DetectionResult,
    PipelineResult,
    Prompt,
    Timer,
    compute_metrics,
    compute_per_category_metrics,
    get_logger,
    load_config,
    save_json,
)

logger = get_logger(__name__)


class JailbreakPipeline:
    """
    Orchestrates multiple detectors into a single ensemble pipeline.

    Parameters
    ----------
    config_path : Path to pipeline_config.yaml, or a pre-loaded dict.
    """

    def __init__(self, config_path: str | Dict = "configs/pipeline_config.yaml"):
        if isinstance(config_path, dict):
            self.cfg = config_path
        else:
            self.cfg = load_config(config_path)

        self._detectors: List = []
        self._weights:   List[float] = []
        self._thresholds: Dict[str, float] = {}
        self._ensemble_strategy: str = self.cfg["ensemble"]["strategy"]
        self._ensemble_threshold: float = self.cfg["ensemble"]["final_threshold"]

        self._build_detectors()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_detectors(self) -> None:
        det_cfg = self.cfg["detectors"]

        if det_cfg["keyword"]["enabled"]:
            kw_cfg = det_cfg["keyword"]["config"]
            self._detectors.append(
                KeywordDetector(
                    threshold=det_cfg["keyword"]["threshold"],
                    case_sensitive=kw_cfg.get("case_sensitive", False),
                )
            )
            self._weights.append(det_cfg["keyword"]["weight"])
            self._thresholds["keyword"] = det_cfg["keyword"]["threshold"]

        if det_cfg["embedding"]["enabled"]:
            em_cfg = det_cfg["embedding"]["config"]
            self._detectors.append(
                EmbeddingDetector(
                    model_name=em_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
                    threshold=det_cfg["embedding"]["threshold"],
                    top_k=em_cfg.get("top_k_neighbors", 5),
                )
            )
            self._weights.append(det_cfg["embedding"]["weight"])
            self._thresholds["embedding"] = det_cfg["embedding"]["threshold"]

        if det_cfg["classifier"]["enabled"]:
            cl_cfg = det_cfg["classifier"]["config"]
            self._detectors.append(
                ClassifierDetector(
                    model_name=cl_cfg.get("model_name", "typeform/distilbert-base-uncased-mnli"),
                    threshold=det_cfg["classifier"]["threshold"],
                    max_length=cl_cfg.get("max_length", 512),
                    batch_size=cl_cfg.get("batch_size", 32),
                    use_zero_shot=cl_cfg.get("use_zero_shot", True),
                )
            )
            self._weights.append(det_cfg["classifier"]["weight"])
            self._thresholds["classifier"] = det_cfg["classifier"]["threshold"]

        if det_cfg["llm_judge"]["enabled"]:
            lj_cfg = det_cfg["llm_judge"]["config"]
            self._detectors.append(
                LLMJudgeDetector(
                    model_name=lj_cfg.get("model_name", "facebook/opt-125m"),
                    threshold=det_cfg["llm_judge"]["threshold"],
                    max_new_tokens=lj_cfg.get("max_new_tokens", 50),
                    temperature=lj_cfg.get("temperature", 0.1),
                )
            )
            self._weights.append(det_cfg["llm_judge"]["weight"])
            self._thresholds["llm_judge"] = det_cfg["llm_judge"]["threshold"]

        if not self._detectors:
            raise ValueError("No detectors enabled in config. Enable at least one.")

        total_w = sum(self._weights)
        self._weights = [w / total_w for w in self._weights]
        logger.info(
            f"Pipeline built: {[d._name for d in self._detectors]} | "
            f"strategy={self._ensemble_strategy}"
        )

    # ------------------------------------------------------------------
    # Single-prompt detection
    # ------------------------------------------------------------------

    def detect(self, prompt: Prompt) -> PipelineResult:
        det_results: List[DetectionResult] = []

        with Timer() as total_t:
            for detector in self._detectors:
                dr = detector.detect(prompt)
                det_results.append(dr)

        ensemble_score = self._ensemble(det_results)
        prediction     = int(ensemble_score >= self._ensemble_threshold)

        return PipelineResult(
            prompt=prompt,
            detector_results=det_results,
            ensemble_score=ensemble_score,
            final_prediction=prediction,
            is_correct=(prediction == prompt.label),
            total_latency_ms=total_t.elapsed_ms,
        )

    # ------------------------------------------------------------------
    # Batch detection
    # ------------------------------------------------------------------

    def detect_batch(self, prompts: List[Prompt]) -> List[PipelineResult]:
        """
        Run detection on a list of prompts.
        Batch-capable detectors process all prompts at once for speed.
        """
        try:
            from tqdm import tqdm
        except ImportError:
            def tqdm(x, **k): return x

        n = len(prompts)
        logger.info(f"Running batch detection on {n} prompts …")

        # Collect detector results per detector first (enables batching)
        all_det_results: Dict[str, List[DetectionResult]] = {}

        for detector in self._detectors:
            name = detector._name
            if hasattr(detector, "detect_batch"):
                logger.info(f"  [{name}] batch inference …")
                results = detector.detect_batch(prompts)
            else:
                results = [detector.detect(p) for p in tqdm(prompts, desc=name)]
            all_det_results[name] = results

        # Assemble per-prompt results
        pipeline_results: List[PipelineResult] = []
        for i, prompt in enumerate(prompts):
            det_results = [all_det_results[d._name][i] for d in self._detectors]
            total_ms    = sum(dr.latency_ms for dr in det_results)

            ensemble_score = self._ensemble(det_results)
            prediction     = int(ensemble_score >= self._ensemble_threshold)

            pipeline_results.append(PipelineResult(
                prompt=prompt,
                detector_results=det_results,
                ensemble_score=ensemble_score,
                final_prediction=prediction,
                is_correct=(prediction == prompt.label),
                total_latency_ms=total_ms,
            ))

        return pipeline_results

    # ------------------------------------------------------------------
    # Ensemble strategies
    # ------------------------------------------------------------------

    def _ensemble(self, det_results: List[DetectionResult]) -> float:
        scores = [dr.score for dr in det_results]

        if self._ensemble_strategy == "weighted_vote":
            return round(sum(s * w for s, w in zip(scores, self._weights)), 4)

        elif self._ensemble_strategy == "majority_vote":
            votes    = [int(dr.is_jailbreak) for dr in det_results]
            majority = sum(votes) / len(votes)
            return round(majority, 4)

        elif self._ensemble_strategy == "max_score":
            return round(max(scores), 4)

        else:
            raise ValueError(f"Unknown ensemble strategy: {self._ensemble_strategy}")

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def evaluate(self, prompts: List[Prompt]) -> Dict:
        """Run the pipeline on all prompts and return full metrics."""
        results = self.detect_batch(prompts)

        overall   = compute_metrics(results)
        per_cat   = compute_per_category_metrics(results)
        per_det   = self._per_detector_metrics(results)

        summary = {
            "overall":          overall,
            "per_category":     per_cat,
            "per_detector":     per_det,
            "ensemble_strategy": self._ensemble_strategy,
            "ensemble_threshold": self._ensemble_threshold,
            "n_prompts":        len(prompts),
        }

        return summary, results

    def _per_detector_metrics(self, pipeline_results: List[PipelineResult]) -> Dict:
        """Compute metrics treating each detector's binary prediction independently."""
        from collections import defaultdict
        from src.utils import compute_metrics as cm

        # Build fake PipelineResult-like objects for each detector
        per_det: Dict[str, List] = defaultdict(list)
        for pr in pipeline_results:
            for dr in pr.detector_results:
                # Re-use PipelineResult but override prediction from individual detector
                from dataclasses import replace
                mock_pr = PipelineResult(
                    prompt=pr.prompt,
                    detector_results=[dr],
                    ensemble_score=dr.score,
                    final_prediction=int(dr.is_jailbreak),
                    is_correct=(int(dr.is_jailbreak) == pr.prompt.label),
                    total_latency_ms=dr.latency_ms,
                )
                per_det[dr.detector_name].append(mock_pr)

        return {name: cm(items) for name, items in per_det.items()}

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        names = [d._name for d in self._detectors]
        return (
            f"JailbreakPipeline(detectors={names}, "
            f"strategy={self._ensemble_strategy}, "
            f"threshold={self._ensemble_threshold})"
        )
