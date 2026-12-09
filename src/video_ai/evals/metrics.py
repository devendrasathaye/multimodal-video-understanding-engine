"""Reproducible evaluation metrics for ASR, scene detection, retrieval, grounding, and system."""

import math
import re
from pathlib import Path

from pydantic import BaseModel

_WORD_RE = re.compile(r"[a-z0-9']+")
_SPACE_RE = re.compile(r"\s+")


class TimeInterval(BaseModel):
    """Closed-open temporal interval in seconds."""

    start: float
    end: float


class SceneEvalMetrics(BaseModel):
    """Scene/event boundary detection metrics."""

    precision: float
    recall: float
    f1: float
    true_positives: int
    predicted_count: int
    ground_truth_count: int


class RetrievalEvalMetrics(BaseModel):
    """Timestamp-aware retrieval metrics."""

    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    query_count: int


class GroundingCase(BaseModel):
    """Ground-truth expectation for a QA grounding evaluation example."""

    question_id: str
    expected_insufficient: bool = False
    expected_keywords: list[str] = []
    expected_interval: TimeInterval | None = None
    ordered_expected_intervals: list[TimeInterval] = []


class GroundingPrediction(BaseModel):
    """System prediction captured for grounding evaluation."""

    insufficient_evidence: bool
    answer: str
    evidence_texts: list[str] = []
    cited_intervals: list[TimeInterval] = []


class GroundingEvalMetrics(BaseModel):
    """Answer grounding and temporal reasoning metrics."""

    claim_support_rate: float
    insufficient_evidence_accuracy: float
    timestamp_tolerance_accuracy: float
    event_order_accuracy: float
    case_count: int


class SystemEvalMetrics(BaseModel):
    """Resource and runtime system metrics."""

    processing_seconds: float
    video_duration_seconds: float
    seconds_per_video_minute: float
    peak_traced_memory_mb: float
    storage_bytes: int
    storage_mb_per_media_hour: float
    failure_rate: float


def _levenshtein_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) over normalized alphanumeric word tokens."""
    ref_words = _WORD_RE.findall(reference.lower())
    hyp_words = _WORD_RE.findall(hypothesis.lower())
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    edits = _levenshtein_distance(ref_words, hyp_words)
    return round(edits / len(ref_words), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) over normalized text."""
    ref_norm = _SPACE_RE.sub(" ", reference.strip().lower())
    hyp_norm = _SPACE_RE.sub(" ", hypothesis.strip().lower())
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    edits = _levenshtein_distance(ref_norm, hyp_norm)
    return round(edits / len(ref_norm), 4)


def temporal_iou(a: TimeInterval, b: TimeInterval) -> float:
    """Compute 1D temporal Intersection-over-Union between two intervals."""
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    if inter <= 0.0:
        return 0.0
    union = max(a.end, b.end) - min(a.start, b.start)
    return inter / union if union > 0.0 else 0.0


def evaluate_scenes(
    predicted: list[TimeInterval],
    ground_truth: list[TimeInterval],
    *,
    iou_threshold: float = 0.5,
) -> SceneEvalMetrics:
    """Compute precision, recall, and F1 for scene/event boundaries via 1-to-1 IoU matching."""
    if not predicted and not ground_truth:
        return SceneEvalMetrics(
            precision=1.0,
            recall=1.0,
            f1=1.0,
            true_positives=0,
            predicted_count=0,
            ground_truth_count=0,
        )

    candidates: list[tuple[float, int, int]] = []
    for p_idx, p_int in enumerate(predicted):
        for g_idx, g_int in enumerate(ground_truth):
            iou = temporal_iou(p_int, g_int)
            if iou >= iou_threshold:
                candidates.append((iou, p_idx, g_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    for _, p_idx, g_idx in candidates:
        if p_idx not in matched_pred and g_idx not in matched_gt:
            matched_pred.add(p_idx)
            matched_gt.add(g_idx)

    tp = len(matched_pred)
    precision = round(tp / len(predicted), 4) if predicted else 0.0
    recall = round(tp / len(ground_truth), 4) if ground_truth else 0.0
    f1 = (
        round((2 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0.0
        else 0.0
    )
    return SceneEvalMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=tp,
        predicted_count=len(predicted),
        ground_truth_count=len(ground_truth),
    )


def evaluate_retrieval(
    queries: list[tuple[list[TimeInterval], list[TimeInterval]]],
    *,
    iou_threshold: float = 0.3,
) -> RetrievalEvalMetrics:
    """Compute Recall@1, Recall@3, Recall@5, MRR, and nDCG@5 over timestamped queries."""
    if not queries:
        return RetrievalEvalMetrics(
            recall_at_1=0.0,
            recall_at_3=0.0,
            recall_at_5=0.0,
            mrr=0.0,
            ndcg_at_5=0.0,
            query_count=0,
        )

    r1_sum = 0.0
    r3_sum = 0.0
    r5_sum = 0.0
    mrr_sum = 0.0
    ndcg_sum = 0.0

    for retrieved, relevant in queries:
        if not relevant:
            continue
        matched_gt: set[int] = set()
        rel_flags: list[bool] = []
        for hit in retrieved[:5]:
            best_gt_idx: int | None = None
            best_iou = 0.0
            for gt_idx, rel in enumerate(relevant):
                if gt_idx in matched_gt:
                    continue
                iou = temporal_iou(hit, rel)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            if best_gt_idx is not None:
                matched_gt.add(best_gt_idx)
                rel_flags.append(True)
            else:
                rel_flags.append(False)

        r1_sum += 1.0 if any(rel_flags[:1]) else 0.0
        r3_sum += 1.0 if any(rel_flags[:3]) else 0.0
        r5_sum += 1.0 if any(rel_flags[:5]) else 0.0

        rr = 0.0
        for rank, is_rel in enumerate(rel_flags, start=1):
            if is_rel:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        dcg = sum(
            (1.0 / math.log2(rank + 1)) for rank, is_rel in enumerate(rel_flags, start=1) if is_rel
        )
        ideal_hits = min(len(relevant), 5)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        ndcg_sum += (dcg / idcg) if idcg > 0.0 else 0.0

    n = len(queries)
    return RetrievalEvalMetrics(
        recall_at_1=round(r1_sum / n, 4),
        recall_at_3=round(r3_sum / n, 4),
        recall_at_5=round(r5_sum / n, 4),
        mrr=round(mrr_sum / n, 4),
        ndcg_at_5=round(ndcg_sum / n, 4),
        query_count=n,
    )


def _within_tolerance(
    cited: TimeInterval,
    expected: TimeInterval,
    tolerance_seconds: float,
) -> bool:
    overlaps = min(cited.end, expected.end) > max(cited.start, expected.start)
    if overlaps:
        return True
    return (
        abs(cited.start - expected.start) <= tolerance_seconds
        and abs(cited.end - expected.end) <= tolerance_seconds
    )


def evaluate_grounding(
    cases: list[tuple[GroundingCase, GroundingPrediction]],
    *,
    timestamp_tolerance_seconds: float = 1.0,
) -> GroundingEvalMetrics:
    """Evaluate answer claim support, insufficient-evidence detection, timestamps, and order."""
    if not cases:
        return GroundingEvalMetrics(
            claim_support_rate=0.0,
            insufficient_evidence_accuracy=0.0,
            timestamp_tolerance_accuracy=0.0,
            event_order_accuracy=0.0,
            case_count=0,
        )

    insuff_correct = 0
    support_scores: list[float] = []
    ts_hits: list[float] = []
    order_hits: list[float] = []

    for case, pred in cases:
        if case.expected_insufficient == pred.insufficient_evidence:
            insuff_correct += 1

        if not case.expected_insufficient and case.expected_keywords:
            evidence_blob = " ".join([pred.answer, *pred.evidence_texts]).lower()
            matched = sum(1 for kw in case.expected_keywords if kw.lower() in evidence_blob)
            support_scores.append(matched / len(case.expected_keywords))

        if not case.expected_insufficient and case.expected_interval is not None:
            hit = any(
                _within_tolerance(c, case.expected_interval, timestamp_tolerance_seconds)
                for c in pred.cited_intervals
            )
            ts_hits.append(1.0 if hit else 0.0)

        if case.ordered_expected_intervals:
            matched_positions: list[int] = []
            for exp_int in case.ordered_expected_intervals:
                pos = next(
                    (
                        idx
                        for idx, c in enumerate(pred.cited_intervals)
                        if _within_tolerance(c, exp_int, timestamp_tolerance_seconds)
                    ),
                    None,
                )
                if pos is not None:
                    matched_positions.append(pos)
            in_order = len(matched_positions) == len(
                case.ordered_expected_intervals
            ) and matched_positions == sorted(matched_positions)
            order_hits.append(1.0 if in_order else 0.0)

    return GroundingEvalMetrics(
        claim_support_rate=round(sum(support_scores) / len(support_scores), 4)
        if support_scores
        else 1.0,
        insufficient_evidence_accuracy=round(insuff_correct / len(cases), 4),
        timestamp_tolerance_accuracy=round(sum(ts_hits) / len(ts_hits), 4) if ts_hits else 1.0,
        event_order_accuracy=round(sum(order_hits) / len(order_hits), 4) if order_hits else 1.0,
        case_count=len(cases),
    )


def compute_directory_bytes(path: Path) -> int:
    """Sum file sizes recursively under a directory."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
