
import torch
import torch.nn as nn

# Defining CNN classification block

class BrainTumorClassificationCNN(nn.Module):

  def __init__(self, in_channels, out_features_num_classes, kernel_size=3, padding=1):

    super().__init__()
    self.conv_block1 = nn.Sequential(
        nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2)
    )

    self.conv_block2 = nn.Sequential(
        nn.Conv2d(in_channels=64, out_channels=128, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.Conv2d(in_channels=128, out_channels=128, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2)
    )
    self.conv_block3 = nn.Sequential(
        nn.Conv2d(in_channels=128, out_channels=256, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.Conv2d(in_channels=256, out_channels=256, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.Conv2d(in_channels=256, out_channels=256, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2)
    )
    self.conv_block4 = nn.Sequential(
        nn.Conv2d(in_channels=256, out_channels=512, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(512),
        nn.ReLU(),
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(512),
        nn.ReLU(),
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(512),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2)
    )
    self.conv_block5 = nn.Sequential(
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(512),
        nn.ReLU(),
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(512),
        nn.ReLU(),
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(512),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2)
    )

    # Define Fully Connected layer
    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(in_features=7*7*512, out_features=256, bias=False),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(in_features=256, out_features=out_features_num_classes, bias=False),
    )


  def forward(self, x):
    x = self.conv_block1(x)
    x = self.conv_block2(x)
    x = self.conv_block3(x)
    x = self.conv_block4(x)
    x = self.conv_block5(x)
    logits = self.classifier(x)

    return logits