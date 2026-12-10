"""Image-only dataset backed by the common B1/B2 manifest."""

from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights

from src.data.manifest import ManifestRow


class ProductImages(Dataset):
    def __init__(
        self, data_dir: Path, rows: Sequence[ManifestRow], transform: Callable[[Image.Image], Tensor],
    ) -> None:
        self.data_dir = data_dir
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        row = self.rows[index]
        return self.transform(read_image(self.data_dir / row.image_path)), row.class_index


def read_image(path: Path) -> Image.Image:
    with Image.open(path, formats=("JPEG",)) as original:
        return ImageOps.exif_transpose(original).convert("RGB")


def resnet_transforms(weights: ResNet50_Weights) -> tuple[Callable, Callable]:
    """Use weight-matched normalization and keep evaluation deterministic."""
    evaluate = weights.transforms()
    train = train_transform(evaluate.crop_size, evaluate.interpolation, evaluate.mean, evaluate.std)
    return train, evaluate


def train_transform(size, interpolation, mean, std):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.85, 1.0), interpolation=interpolation, antialias=True),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
