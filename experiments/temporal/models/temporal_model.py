import torch
import torch.nn as nn


class TemporalAMLModel(nn.Module):
    """
    Neural network for temporal financial fraud detection.

    Architecture:
        Input -> 64 -> 32 -> 1

    The model returns raw logits.
    Apply sigmoid during prediction to obtain probabilities.
    """

    def __init__(self, input_size):
        super(TemporalAMLModel, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    model = TemporalAMLModel(input_size=11)

    sample = torch.randn(5, 11)
    output = model(sample)

    print("Temporal AML Model")
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Model architecture:")
    print(model)