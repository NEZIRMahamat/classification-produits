import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from torchvision.models import ResNet50_Weights

from src.data.manifest import ManifestRow
from src.vision.attention import rollout
from src.vision.data import ProductImages, resnet_transforms


class VisionTests(unittest.TestCase):
    def test_evaluation_transform_loads_grayscale_jpeg_as_rgb(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("L", (40, 30), 128).save(root / "product.jpg")
            rows = [ManifestRow("1", "101", "20", 1, "product.jpg")]
            _, evaluate = resnet_transforms(ResNet50_Weights.IMAGENET1K_V2)
            dataset = ProductImages(root, rows, evaluate)

            image, label = dataset[0]
            repeated_image, _ = dataset[0]

        self.assertEqual(image.shape, (3, 224, 224))
        self.assertEqual(label, 1)
        torch.testing.assert_close(image, repeated_image, rtol=0, atol=0)

    def test_attention_rollout_projects_cls_onto_patch_grid(self):
        attention = torch.eye(5)
        attention[0] = torch.tensor([0.0, 0.2, 0.7, 0.0, 0.1])

        patches = rollout([attention[None, None]], grid_size=2)

        torch.testing.assert_close(patches, torch.tensor([[2 / 7, 1.0], [0.0, 1 / 7]]))
