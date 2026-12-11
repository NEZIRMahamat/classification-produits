import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.evaluation import write_evaluation
from src.data.manifest import ManifestRow, load_manifest
from src.data.prepare_manifest import Product, split_catalog, write_manifest


class ManifestTests(unittest.TestCase):
    def test_stratified_split_is_repeatable_and_disjoint(self):
        products = [
            Product(str(index), str(100 + index), str(200 + index), "2" if index % 2 else "10")
            for index in range(24)
        ]
        settings = {"seed": 42, "train_size": 12, "validation_size": 4, "test_size": 4}

        partitions = split_catalog(products, **settings)

        self.assertEqual(partitions, split_catalog(products, **settings))
        self.assertEqual({name: len(rows) for name, rows in partitions.items()}, {
            "train": 12, "validation": 4, "test": 4,
        })
        self.assertEqual(len({row.row_id for rows in partitions.values() for row in rows}), 20)
        for rows in partitions.values():
            self.assertEqual(sum(row.prdtypecode == "2" for row in rows), len(rows) // 2)

    def test_written_manifest_preserves_partitions_and_class_indices(self):
        partitions = {
            name: [
                Product(str(start), str(100 + start), str(200 + start), "10"),
                Product(str(start + 1), str(101 + start), str(201 + start), "2"),
            ]
            for name, start in zip(("train", "validation", "test"), (0, 2, 4))
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            write_manifest(path, partitions, ["2", "10"])
            loaded = load_manifest(path)

        self.assertEqual(set(loaded), set(partitions))
        for split, rows in loaded.items():
            self.assertEqual([row.row_id for row in rows], [row.row_id for row in partitions[split]])
            self.assertEqual({row.prdtypecode: row.class_index for row in rows}, {"2": 0, "10": 1})

    def test_manifest_rejects_product_in_two_partitions(self):
        train_product = Product("1", "101", "201", "10")
        repeated_product = Product("2", "101", "202", "10")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            write_manifest(path, {"train": [train_product], "test": [repeated_product]}, ["10"])
            with self.assertRaisesRegex(ValueError, "produit dupliqué"):
                load_manifest(path)


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_confusion_matrix_for_known_predictions(self):
        examples = [
            ManifestRow("1", "101", "10", 0, "one.jpg"),
            ManifestRow("2", "102", "10", 0, "two.jpg"),
            ManifestRow("3", "103", "20", 1, "three.jpg"),
        ]
        with TemporaryDirectory() as directory:
            output = Path(directory)
            metrics = write_evaluation(output, examples, [0, 0, 0])
            with (output / "confusion_matrix.csv").open(newline="", encoding="utf-8") as stream:
                matrix = list(csv.reader(stream))

        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["f1_weighted"], 8 / 15)
        self.assertEqual(matrix, [["true_prdtypecode", "10", "20"], ["10", "2", "0"], ["20", "1", "0"]])
