"""Model definitions for the Chest X-Ray AI educational prototype."""

import torch
from torch import nn
from torchvision import models


class PneumoniaCNN(nn.Module):
    """CNN for 1-channel 28x28 images with two output classes."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def create_multilabel_resnet18(num_classes: int = 6) -> nn.Module:
    """
    Create the exact ResNet18 structure used by the ChestMNIST experiment:
    one grayscale input channel and six output logits.

    The layer names intentionally match torchvision ResNet18 checkpoint keys.
    """
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class GradCAM:
    """Minimal Grad-CAM implementation for a selected model layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations = None
        self.gradients = None
        self.hook = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output) -> None:
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, gradient) -> None:
        self.gradients = gradient

    def generate(self, input_tensor: torch.Tensor, class_index: int) -> torch.Tensor:
        """
        Return a normalized CAM tensor with shape [1, 1, H, W].
        Do not call this method inside torch.no_grad()/inference_mode().
        """
        self.model.zero_grad(set_to_none=True)
        self.gradients = None
        self.activations = None

        with torch.enable_grad():
            logits = self.model(input_tensor)
            score = logits[:, class_index].sum()
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM could not capture activations/gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))

        cam = torch.nn.functional.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.detach()

    def close(self) -> None:
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
