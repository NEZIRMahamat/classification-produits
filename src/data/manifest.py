"""Read the same product partitions and class mapping in B1 and B2."""

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ManifestRow:
    row_id: str
    productid: str
    prdtypecode: str
    class_index: int
    image_path: str


def load_manifest(path: Path) -> dict[str, list[ManifestRow]]:
    """Return records in manifest order, grouped by the original split."""
    partitions: dict[str, list[ManifestRow]] = {"train": [], "validation": [], "test": []}
    row_ids: set[str] = set()
    product_ids: set[str] = set()
    codes_by_partition: dict[str, set[str]] = {split: set() for split in partitions}
    class_indices: dict[str, int] = {}
    required = {"row_id", "productid", "prdtypecode", "class_index", "split", "image_path"}

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: colonnes du manifeste manquantes.")
        for line in reader:
            if not all(line[column] for column in required):
                raise ValueError(f"{path}: valeur manquante à la ligne {reader.line_num}.")
            split = line["split"]
            if split not in partitions:
                raise ValueError(f"{path}: partition inconnue : {split}.")
            row = ManifestRow(
                row_id=line["row_id"],
                productid=line["productid"],
                prdtypecode=line["prdtypecode"],
                class_index=int(line["class_index"]),
                image_path=line["image_path"],
            )
            if row.row_id in row_ids or row.productid in product_ids:
                raise ValueError(f"{path}: ligne ou produit dupliqué : {row.row_id} / {row.productid}.")
            if class_indices.setdefault(row.prdtypecode, row.class_index) != row.class_index:
                raise ValueError(f"{path}: indices incohérents pour la classe {row.prdtypecode}.")
            row_ids.add(row.row_id)
            product_ids.add(row.productid)
            codes_by_partition[split].add(row.prdtypecode)
            partitions[split].append(row)

    expected_mapping = {
        code: index for index, code in enumerate(sorted(class_indices, key=int))
    }
    if class_indices != expected_mapping:
        raise ValueError(f"{path}: les indices doivent suivre l’ordre numérique des codes de classe.")
    for split, codes in codes_by_partition.items():
        if not codes or codes != class_indices.keys():
            raise ValueError(f"{path}: partition {split} vide ou classes manquantes.")
    return partitions
