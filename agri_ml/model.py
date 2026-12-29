from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torchvision.models import ResNet18_Weights, resnet18


class CropCNNLSTM(nn.Module):
    """Encode each field image with a CNN, then classify its time sequence with an LSTM."""

    def __init__(self, class_count: int, pretrained: bool = False, hidden_size: int = 128):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        feature_size = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.cnn = backbone
        self.lstm = nn.LSTM(feature_size, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(hidden_size, class_count))

    def forward(self, images: torch.Tensor, lengths: torch.Tensor, encoded: bool = False) -> torch.Tensor:
        if encoded:
            # Optional cached CNN embeddings speed up training when the backbone
            # is frozen; the default public path still accepts image tensors.
            encoded_features = images
        else:
            batch, steps, channels, height, width = images.shape
            encoded_features = self.cnn(images.reshape(batch * steps, channels, height, width))
            encoded_features = encoded_features.reshape(batch, steps, -1)
        packed = pack_padded_sequence(encoded_features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(hidden[-1])
