import torch
import math
from torchvision.transforms import v2

MEAN = [0.485, 0.456, 0.406]       # ImageNet statistics
STD = [0.229, 0.224, 0.225]

TRIVIAL = v2.TrivialAugmentWide()

def to_input(x, out = 224):
    """takes an input, either for uint8 or float, rezises it and normalise it, the input can be after augment(for training) or without it for prediction"""
    x = v2.functional.to_dtype(x, torch.float32, scale = True)
    if x.shape[-1] != out:
        x = v2.functional.resize(x, [out, out], antialias= True)
    return v2.functional.normalize(x, MEAN, STD)

def dihedral(x, k):
    """rotates an image by k*90 degree"""
    x = torch.rot90(x, k%4,dims=(-2, -1))
    if k>=4:
        return x.flip(-1)
    return x

def random_dihedral(x):
    """rotates a batch of images"""
    ks = torch.randint(0, 8, (len(x),)).tolist()
    return torch.stack([dihedral(image,k) for image, k in zip(x, ks)])



def random_factors(x, strenght):
    """a random factor per image"""
    return 1 + strenght * (2*torch.rand(len(x), 1, 1, 1, device = x.device)-1 ) #[1-s, 1+s]



def grey(x):
    """grey level of pixels"""
    return 0.299 * x[:,0:1] + 0.587* x[:, 1:2] + 0.114* x[:, 2:3] # slice 0:1 keeps the dimension as b,1,h,w

def rotate_hue(x, hue):
    angle = hue * 2 *math.pi*(2*torch.rand(len(x), 1,1,1, device= x.device)-1)#[-hue, hue]
    r, g, b= x[:, 0:1], x[:, 1:2], x[:, 2:3]
    cross = torch.cat([b-g, r-b, g-r], dim = 1)/math.sqrt(3)
    mean = x.mean(dim=1, keepdim=True)
    return angle.cos()*x + angle.sin() * cross + (1-angle.cos()) * mean #rodrigues formula, a rotation in 3d space around the axis (r=b=g)




def colour_jitter(x, brightness = 0.1, contrast = 0.1, saturation = 0.1, hue = 0.02):#we didn't use torchvision version cause it draws a factor for each image, taking more time
    x = (x* random_factors(x, brightness)).clamp(0,1)
    mean = grey(x).mean(dim = (1,2,3), keepdim=True)
    x= ((x-mean)*random_factors(x, contrast)+mean(x)).clamp(0,1)
    x=((x - grey(x)) * random_factors(x, saturation) + grey(x)).clamp(0, 1)
    return rotate_hue(x, hue).clamp(0, 1)




def random_resized_crop(x, scale=(0.8, 1.0)):
    """a random crop of 80-100 % of its area, resized back to its size"""
    crop = v2.RandomResizedCrop(x.shape[-1], scale=scale, antialias=True)
    return torch.stack([crop(image) for image in x])



def trivial_augment(x):
    """TrivialAugmentWide (Müller & Hutter 2021): one random operation per image. x: uint8."""
    return torch.stack([TRIVIAL(image) for image in x])




def augment(x, components):
    """Training augmentation: uint8 images in, float images in [0, 1] out, same size.
    Uses the image operations named in components."""
    if "dihedral" in components:
        x = random_dihedral(x)
    if "trivial" in components:
        x = trivial_augment(x)
    x = x.float()/255
    if "rrc" in components:
        x = random_resized_crop(x)
    if "jitter" in components:
        x = colour_jitter(x)
    return x