"""Small dependency-free metrics helpers shared by final evaluators."""

from __future__ import annotations


def classification_metrics_from_confusion(confusion: list[list[int]]) -> dict[str, float | int]:
    """Compute top-1 accuracy and macro-F1 over the full registered label set.

    Rows are ground-truth labels and columns are predictions.  Classes with no
    support are retained in the macro average as zero-F1; that makes a broken
    split or an accidental class omission visible instead of silently changing
    the denominator.
    """

    n_classes = len(confusion)
    if any(len(row) != n_classes for row in confusion):
        raise ValueError("confusion matrix must be square")
    total = sum(sum(int(value) for value in row) for row in confusion)
    correct = sum(int(confusion[index][index]) for index in range(n_classes))
    f1_values = []
    for index in range(n_classes):
        true_count = sum(int(value) for value in confusion[index])
        pred_count = sum(int(row[index]) for row in confusion)
        denom = true_count + pred_count
        f1_values.append((2.0 * int(confusion[index][index]) / denom) if denom else 0.0)
    return {
        "accuracy": (correct / total) if total else float("nan"),
        "macro_f1": (sum(f1_values) / n_classes) if n_classes else float("nan"),
        "correct": correct,
        "total": total,
    }
