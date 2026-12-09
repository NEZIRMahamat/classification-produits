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
        with Image.open(self.data_dir / row.image_path, formats=("JPEG",)) as original:
            rgb_image = ImageOps.exif_transpose(original).convert("RGB")
        return self.transform(rgb_image), row.class_index


def resnet_transforms(weights: ResNet50_Weights) -> tuple[Callable, Callable]:
    """Use weight-matched normalization and keep evaluation deterministic."""
    evaluate = weights.transforms()
    train = transforms.Compose([
        transforms.RandomResizedCrop(
            evaluate.crop_size, scale=(0.85, 1.0), interpolation=evaluate.interpolation, antialias=True,
        ),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(evaluate.mean, evaluate.std),
    ])
    return train, evaluate
