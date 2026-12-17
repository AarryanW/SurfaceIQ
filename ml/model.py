from torch import nn
from torchvision import models

def build_model(num_classes=6, pretrained=True):
    weights=models.ResNet18_Weights.DEFAULT if pretrained else None
    model=models.resnet18(weights=weights)
    model.fc=nn.Linear(model.fc.in_features,num_classes)
    return model
