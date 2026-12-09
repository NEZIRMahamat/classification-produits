"""Build the common stratified train/validation/test manifest for B1 and B2."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Product:
    row_id: str
    productid: str
    imageid: str
    prdtypecode: str

    @property
    def image_path(self) -> str:
        return f"images/image_train/image_{self.imageid}_product_{self.productid}.jpg"


def read_indexed_csv(path: Path, columns: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """Index a Rakuten CSV by its unnamed first column."""
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        if not headers or headers[0] != "" or not set(columns).issubset(headers):
            raise ValueError(f"{path}: colonne d’identifiant ou colonnes attendues manquantes.")
        for row in reader:
            row_id = row[""]
            if not row_id or not row_id.isascii() or not row_id.isdecimal():
                raise ValueError(f"{path}: identifiant absent ou invalide (ligne {reader.line_num}).")
            if row_id in records:
                raise ValueError(f"{path}: identifiant dupliqué : {row_id}.")
            records[row_id] = {column: row[column] for column in columns}
    return records


def load_catalog(data_dir: Path) -> list[Product]:
    features = read_indexed_csv(data_dir / "X_train_update.csv", ("productid", "imageid"))
    labels = read_indexed_csv(data_dir / "Y_train_CVw08PX.csv", ("prdtypecode",))
    if features.keys() != labels.keys():
        raise ValueError(
            "Identifiants différents entre X et Y : "
            f"{len(features.keys() - labels.keys())} sans label, "
            f"{len(labels.keys() - features.keys())} sans produit."
        )

    products = []
    seen_product_ids = set()
    for row_id in sorted(features, key=int):
        productid = features[row_id]["productid"]
        imageid = features[row_id]["imageid"]
        code = labels[row_id]["prdtypecode"]
        identifiers = (productid, imageid, code)
        if not all(value and value.isascii() and value.isdecimal() for value in identifiers):
            raise ValueError(f"Produit, image ou code cible invalide pour la ligne {row_id}.")
        if productid in seen_product_ids:
            raise ValueError(f"Produit dupliqué : {productid}. Le split risquerait une fuite de données.")
        seen_product_ids.add(productid)
        products.append(Product(row_id, productid, imageid, code))
    return products


def split_catalog(
    products: list[Product], *, seed: int, train_size: int, validation_size: int, test_size: int
) -> dict[str, list[Product]]:
    sample_size = train_size + validation_size + test_size
    if min(train_size, validation_size, test_size) <= 0 or sample_size > len(products):
        raise ValueError(f"Tailles de partitions incompatibles avec le catalogue ({len(products)} produits).")

    sample = products
    if sample_size < len(products):
        sample, _ = train_test_split(
            products, train_size=sample_size, random_state=seed,
            stratify=[product.prdtypecode for product in products],
        )
    train, holdout = train_test_split(
        sample, train_size=train_size, random_state=seed,
        stratify=[product.prdtypecode for product in sample],
    )
    validation, test = train_test_split(
        holdout, train_size=validation_size, random_state=seed,
        stratify=[product.prdtypecode for product in holdout],
    )

    classes = {product.prdtypecode for product in products}
    partitions = {"train": train, "validation": validation, "test": test}
    for name, partition in partitions.items():
        missing = classes - {product.prdtypecode for product in partition}
        if missing:
            raise ValueError(f"Classes absentes de la partition {name} : {', '.join(sorted(missing))}.")
    return partitions


def verify_images(data_dir: Path, partitions: dict[str, list[Product]]) -> None:
    unreadable = []
    for partition in partitions.values():
        for product in partition:
            try:
                with Image.open(data_dir / product.image_path, formats=("JPEG",)) as image:
                    image.load()
            except (OSError, Image.DecompressionBombError):
                unreadable.append(product.image_path)
    if unreadable:
        raise ValueError(
            f"{len(unreadable)} JPEG manquant(s) ou illisible(s) dans le split. "
            f"Vérifiez l’extraction de l’archive. Exemples : {', '.join(unreadable[:5])}."
        )


def write_manifest(path: Path, partitions: dict[str, list[Product]], codes: list[str]) -> None:
    class_indices = {code: index for index, code in enumerate(codes)}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False,
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                ["row_id", "productid", "imageid", "prdtypecode", "class_index", "split", "image_path"]
            )
            for name, products in partitions.items():
                for product in sorted(products, key=lambda product: int(product.row_id)):
                    writer.writerow([
                        product.row_id, product.productid, product.imageid, product.prdtypecode,
                        class_indices[product.prdtypecode], name, product.image_path,
                    ])
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/preprocessing.json"))
    parser.add_argument("--output", type=Path, help="Par défaut : <data-dir>/manifest.csv.")
    args = parser.parse_args()
    output = args.output or args.data_dir / "manifest.csv"

    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        products = load_catalog(args.data_dir)
        partitions = split_catalog(products, **config)
        verify_images(args.data_dir, partitions)
        codes = sorted({product.prdtypecode for product in products}, key=int)
        write_manifest(output, partitions, codes)
    except (OSError, ValueError, TypeError, csv.Error) as error:
        parser.exit(1, f"Erreur : {error}\n")

    print(f"{output} : {sum(map(len, partitions.values()))} produits, {len(codes)} classes.")
    counts = {
        name: Counter(product.prdtypecode for product in partition)
        for name, partition in partitions.items()
    }
    for code in codes:
        values = ", ".join(f"{name}={by_class[code]}" for name, by_class in counts.items())
        print(f"{code}: {values}")
    print("Total : " + ", ".join(f"{name}={len(rows)}" for name, rows in partitions.items()))


if __name__ == "__main__":
    main()
