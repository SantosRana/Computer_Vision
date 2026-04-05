import torch.nn as nn

class LandmarkClassifier(nn.Module):
    """A simple feedforward neural network for classifying hand landmarks."""
    
    def __init__(self, input_size, hidden_sizes: list, output_size):
        super(LandmarkClassifier, self).__init__()
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.5))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        return self.classifier(x)