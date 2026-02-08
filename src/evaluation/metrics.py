"""Evaluation metrics for the MDT system."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class EvaluationResults:
    """Results from evaluating on a dataset."""
    dataset_name: str
    method_name: str
    total_samples: int
    correct: int
    accuracy: float
    avg_confidence: float
    avg_icc: float = None
    avg_rounds: float = None
    icc_distribution: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "dataset": self.dataset_name,
            "method": self.method_name,
            "total_samples": self.total_samples,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "avg_confidence": self.avg_confidence,
            "avg_icc": self.avg_icc,
            "avg_rounds": self.avg_rounds,
            "icc_distribution": self.icc_distribution,
        }


def calculate_accuracy(results: list) -> float:
    """Calculate accuracy from list of MDTResult."""
    if not results:
        return 0.0
    correct = sum(1 for r in results if r.is_correct)
    return correct / len(results)


def calculate_metrics(results: list, dataset_name: str, method_name: str) -> EvaluationResults:
    """Calculate comprehensive metrics from results."""
    if not results:
        return EvaluationResults(
            dataset_name=dataset_name,
            method_name=method_name,
            total_samples=0,
            correct=0,
            accuracy=0.0,
            avg_confidence=0.0
        )

    correct = sum(1 for r in results if r.is_correct)
    accuracy = correct / len(results)

    confidences = [r.confidence for r in results]
    avg_confidence = np.mean(confidences) if confidences else 0.0

    # ICC metrics
    all_iccs = []
    all_rounds = []
    for r in results:
        if r.icc_scores:
            all_iccs.extend(r.icc_scores)
            all_rounds.append(r.num_rounds)

    avg_icc = np.mean(all_iccs) if all_iccs else None
    avg_rounds = np.mean(all_rounds) if all_rounds else None

    # ICC distribution
    icc_dist = {"poor": 0, "fair": 0, "good": 0, "excellent": 0}
    for icc in all_iccs:
        if icc < 0.40:
            icc_dist["poor"] += 1
        elif icc < 0.60:
            icc_dist["fair"] += 1
        elif icc < 0.75:
            icc_dist["good"] += 1
        else:
            icc_dist["excellent"] += 1

    return EvaluationResults(
        dataset_name=dataset_name,
        method_name=method_name,
        total_samples=len(results),
        correct=correct,
        accuracy=accuracy,
        avg_confidence=avg_confidence,
        avg_icc=avg_icc,
        avg_rounds=avg_rounds,
        icc_distribution=icc_dist
    )
