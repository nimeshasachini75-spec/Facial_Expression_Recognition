import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchNormCNN(nn.Module):

    def __init__(self, num_classes=7):

        super(BatchNormCNN, self).__init__()

        self.conv1 = nn.Conv2d(
            1, 32, kernel_size=3, padding=1
        )

        self.bn1 = nn.BatchNorm2d(32)

        self.pool = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        self.bn2 = nn.BatchNorm2d(64)

        self.fc1 = nn.Linear(64 * 12 * 12, 128)

        self.bn3 = nn.BatchNorm1d(128)

        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = F.relu(self.bn3(self.fc1(x)))

        x = self.fc2(x)

        return x