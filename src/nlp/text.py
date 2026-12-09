"""Prepare product descriptions without fitting anything to the corpus."""

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from src.data.manifest import ManifestRow
from src.data.prepare_manifest import read_indexed_csv


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.chunks: list[str] = []
        self.hidden = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.hidden = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self.hidden = False

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.chunks.append(data)


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    parser = _TextParser()
    parser.feed(value)
    parser.close()
    text = unicodedata.normalize("NFKC", " ".join(parser.chunks))
    return " ".join(text.split())


@dataclass(frozen=True)
class ProductText:
    designation: str
    description: str

    @property
    def combined(self) -> str:
        return " ".join(filter(None, (self.designation, self.description)))


def load_product_texts(path: Path, examples: Iterable[ManifestRow]) -> dict[str, ProductText]:
    records = read_indexed_csv(path, ("productid", "designation", "description"))
    texts = {}
    for example in examples:
        source = records.get(example.row_id)
        if source is None or source["productid"] != example.productid:
            raise ValueError(f"{path}: produit introuvable pour la ligne {example.row_id}.")
        texts[example.row_id] = ProductText(
            clean_text(source["designation"]), clean_text(source["description"]),
        )
    return texts
