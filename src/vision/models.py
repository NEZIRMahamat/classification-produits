"""Initialize the two pretrained image classifiers and their transforms."""

from torch import nn
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

from src.vision.data import resnet_transforms, train_transform


class TransformerLogits(nn.Module):
    """Expose the same tensor-only forward interface as the CNN."""

    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, images):
        return self.classifier(pixel_values=images).logits


def deit_transforms(processor):
    size = (processor.size["height"], processor.size["width"])
    interpolation = transforms.InterpolationMode[processor.resample.name]
    normalize = transforms.Normalize(processor.image_mean, processor.image_std)
    evaluate = transforms.Compose([
        transforms.Resize(size, interpolation=interpolation, antialias=True),
        transforms.ToTensor(),
        normalize,
    ])
    return train_transform(size, interpolation, processor.image_mean, processor.image_std), evaluate


def build_model(name, config, codes):
    if name == "resnet":
        weights = ResNet50_Weights[config["weights"]]
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(codes))
        return model, (model.layer4, model.fc), *resnet_transforms(weights)

    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(config["model"], revision=config["revision"], use_fast=False)
    classifier = AutoModelForImageClassification.from_pretrained(
        config["model"], revision=config["revision"], num_labels=len(codes),
        id2label=codes, label2id={code: index for index, code in codes.items()},
        ignore_mismatched_sizes=True, weights_only=True,
    )
    layers = classifier.vit.encoder.layer
    trainable_layers = config["trainable_layers"]
    if not 1 <= trainable_layers <= len(layers):
        raise ValueError(f"trainable_layers doit être compris entre 1 et {len(layers)}.")
    trainable = (*layers[-trainable_layers:], classifier.vit.layernorm, classifier.classifier)
    return TransformerLogits(classifier), trainable, *deit_transforms(processor)
