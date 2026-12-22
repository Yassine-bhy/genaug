import torch
from torchvision.transforms import v2

MEAN = [0.485, 0.456, 0.406]       # ImageNet statistics
STD = [0.229, 0.224, 0.225]

def to_input(x, out = 224):
    x = v2.functional.to_dtype(x, torch.float32, scale = True)
    if x.shape[-1] != out:
        x = v2.functional.resize(x, [out, out], antialias= True)
    return v2.functional.normalize(x, MEAN, STD)