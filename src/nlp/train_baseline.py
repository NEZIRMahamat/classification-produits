"""Train TF-IDF and logistic regression on the common product manifest."""

import argparse
import json
from itertools import chain
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data.evaluation import write_csv, write_evaluation
from src.data.manifest import load_manifest
from src.nlp.text import load_product_texts


def train(data_dir: Path, output_dir: Path, config: dict, evaluate_test: bool) -> None:
    partitions = load_manifest(data_dir / "manifest.csv")
    evaluated_splits = ["validation", "test"] if evaluate_test else ["validation"]
    texts = load_product_texts(
        data_dir / "X_train_update.csv",
        chain.from_iterable(partitions[name] for name in ["train", *evaluated_splits]),
    )
    train_rows = partitions["train"]
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=config["min_df"],
            max_features=config["max_features"],
            sublinear_tf=True,
        )),
        ("logistic", LogisticRegression(
            alpha=config["alpha"],
            max_iter=config["max_iter"],
            class_weight="balanced",
        )),
    ])

    # Avoid oversubscribing the CPU on a laptop.
    with threadpool_limits(limits=2):
        pipeline.fit(
            [texts[row.row_id].combined for row in train_rows],
            [row.class_index for row in train_rows],
        )
        for split in evaluated_splits:
            rows = partitions[split]
            predictions = pipeline.predict([texts[row.row_id].combined for row in rows])
            scores = write_evaluation(output_dir / split, rows, predictions)
            print(f"{split}: F1 pondéré={scores['f1_weighted']:.4f}, accuracy={scores['accuracy']:.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_dir / "model.joblib")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    codes = {row.class_index: row.prdtypecode for row in train_rows}
    write_top_terms(pipeline, codes, output_dir / "top_terms.csv", config["top_terms"])
    no_description = sum(not text.description for text in texts.values())
    no_text = sum(not text.combined for text in texts.values())
    print(f"Textes chargés : {len(texts)}, sans description : {no_description}, vides : {no_text}.")
    print(f"Modèle, métriques et termes discriminants : {output_dir}")


def write_top_terms(pipeline: Pipeline, codes: dict[int, str], output: Path, limit: int) -> None:
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["logistic"]
    terms = vectorizer.get_feature_names_out()
    rows = []
    coefficients = classifier.coef_
    if len(classifier.classes_) == 2:
        weights = coefficients[0]
        coefficients = (-weights, weights)
    for class_index, weights in zip(classifier.classes_, coefficients, strict=True):
        ranked = weights.argsort(stable=True)[::-1]
        for feature in ranked[:limit]:
            if weights[feature] > 0:
                rows.append((codes[class_index], terms[feature], weights[feature]))
    write_csv(output, ["prdtypecode", "term", "coefficient"], rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/nlp_baseline.json"))
    parser.add_argument("--output", type=Path, help="Par défaut : <data-dir>/results/nlp/tfidf.")
    parser.add_argument("--evaluate-test", action="store_true", help="Évaluer aussi le test une fois les réglages fixés.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output or args.data_dir / "results" / "nlp" / "tfidf"
    train(args.data_dir, output, config, args.evaluate_test)


if __name__ == "__main__":
    main()
