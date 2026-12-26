import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

class NormedLinear(nn.Module):
    """a last layer that outputs cosine similarities, for LDAM (Cae et al.2019)"""
    def __init__(self, in_features, num_classes):
        super().__init__()
        weight = torch.randn(num_classes, in_features)
        self.weight= nn.Parameter(F.normalize(weight, dim=1))

    def forward(self, x):
        return F.normalize(x, dim=1) @ F.normalize(self.weight, dim = 1).T

    
def resnet18(num_classes, normed = False):
    net = models.resnet18(weights = "IMAGENET1K_V1")
    if normed:
        net.fc= NormedLinear(net.fc.in_features, num_classes)
    else:
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net

