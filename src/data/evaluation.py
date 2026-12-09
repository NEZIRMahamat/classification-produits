"""Export comparable classification results for B1 and B2."""

import csv
import json
from collections.abc import Iterable, Sequence
from numbers import Integral
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.data.manifest import ManifestRow


def write_evaluation(
    output_dir: Path,
    examples: Sequence[ManifestRow],
    predicted_indices: Iterable[int],
) -> dict[str, float | int]:
    """Evaluate one split; predictions must be in the same order as its records."""
    predictions = list(predicted_indices)
    if not examples or len(predictions) != len(examples):
        raise ValueError("Il faut exactement une prédiction par produit de la partition non vide.")

    codes_by_index = {row.class_index: row.prdtypecode for row in examples}
    indices = sorted(codes_by_index)
    if any(not isinstance(index, Integral) or index not in codes_by_index for index in predictions):
        raise ValueError("Une prédiction ne correspond à aucun indice de classe du manifeste.")

    targets = [row.class_index for row in examples]
    codes = [codes_by_index[index] for index in indices]
    _, _, class_f1, support = precision_recall_fscore_support(
        targets, predictions, labels=indices, average=None, zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=indices)
    normalized_matrix = confusion_matrix(targets, predictions, labels=indices, normalize="true")
    metrics = {
        "n_examples": len(examples),
        "accuracy": float(accuracy_score(targets, predictions)),
        "f1_weighted": float(class_f1 @ support / len(examples)),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    write_csv(output_dir / "class_f1.csv", ["prdtypecode", "f1", "support"], zip(codes, class_f1, support))
    matrix_header = ["true_prdtypecode", *codes]
    write_csv(
        output_dir / "confusion_matrix.csv",
        matrix_header,
        ((code, *row) for code, row in zip(codes, matrix)),
    )
    write_csv(
        output_dir / "confusion_matrix_normalized.csv",
        matrix_header,
        ((code, *row) for code, row in zip(codes, normalized_matrix)),
    )
    write_csv(
        output_dir / "predictions.csv",
        ["row_id", "true_prdtypecode", "predicted_prdtypecode"],
        ((row.row_id, row.prdtypecode, codes_by_index[index]) for row, index in zip(examples, predictions)),
    )
    return metrics


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Iterable[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
