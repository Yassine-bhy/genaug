import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from losses import soft_cross_entropy, soft_targets
from transforms import (TRIVIAL, augment, colour_jitter, dihedral, grey, random_dihedral, random_factors,
                        random_resized_crop, rotate_hue, trivial_augment)

OUT = Path("playground/output")


def dihedral_toy():
    """The 8 symmetries of a square on a 3 x 3 grid of numbers."""
    x = torch.arange(1, 10).reshape(3, 3)
    seen = set()
    for k in range(8):
        y = dihedral(x, k)
        print(k, y.tolist())
        seen.add(tuple(y.flatten().tolist()))
    print("distinct:", len(seen))

def random_toy():
    """random_dihedral: each image of a batch of 4 copies gets its own transform."""
    torch.manual_seed(0)
    x = torch.arange(1, 10).reshape(1, 3, 3).repeat(4, 1, 1, 1)
    for image in random_dihedral(x):
        print(image[0].tolist())

def colours():
    """The pieces of colour_jitter: random factors, grey levels, a hue rotation, the whole jitter."""
    torch.manual_seed(0)
    x = torch.rand(4, 3, 8, 8)
    print("factors:", [round(v, 4) for v in random_factors(x, 0.1).flatten().tolist()])
    pixels = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]).reshape(4, 3, 1, 1)
    print("grey of red, green, blue, white:", [round(v, 3) for v in grey(pixels).flatten().tolist()])
    red_and_grey = torch.tensor([[1.0, 0, 0], [0.5, 0.5, 0.5]]).reshape(2, 3, 1, 1)
    turned = rotate_hue(red_and_grey, 0.5)
    print("red turned:", [round(v, 3) for v in turned[0].flatten().tolist()],
          "| mean", round(turned[0].mean().item(), 3))
    print("grey turned:", [round(v, 3) for v in turned[1].flatten().tolist()])
    y = colour_jitter(x)
    print(f"jitter: {tuple(y.shape)} range [{y.min():.3f}, {y.max():.3f}], "
          f"largest change of a pixel {(y - x).abs().max():.3f}")

def crop():
    """random_resized_crop on 4 copies of a 128 x 128 picture whose channel 0 holds the row number and
    channel 1 the column number: the edges of the result say where each crop was taken."""
    torch.manual_seed(0)
    line = torch.arange(128.0)
    x = torch.stack([line[:, None].expand(128, 128), line[None, :].expand(128, 128), torch.zeros(128, 128)])
    y = random_resized_crop(x.repeat(4, 1, 1, 1))
    for image in y:
        print(f"rows {image[0, 0, 0]:.0f} to {image[0, -1, 0]:.0f} | columns {image[1, 0, 0]:.0f} to {image[1, 0, -1]:.0f}"
              f" | {tuple(image.shape)}")

def trivial():
    """TrivialAugmentWide: one random operation at a random strength per image, uint8 in and out."""
    print(TRIVIAL)
    torch.manual_seed(0)
    x = torch.randint(0, 256, (64, 3, 32, 32), dtype=torch.uint8)
    y = trivial_augment(x)
    same = sum(torch.equal(a, b) for a, b in zip(x, y))
    print(tuple(y.shape), y.dtype, "| images left exactly as they were:", same, "of 64")

def pipeline():
    """augment(): uint8 in, float in [0, 1] out, for a few choices of components."""
    torch.manual_seed(0)
    x = torch.randint(0, 256, (4, 3, 128, 128), dtype=torch.uint8)
    for components in [[], ["jitter"], ["dihedral", "jitter", "rrc", "trivial", "smoothing"]]:
        y = augment(x, components)
        print(components, tuple(y.shape), y.dtype, f"range [{y.min():.3f}, {y.max():.3f}]")
    print("augment [] = x / 255:", torch.equal(augment(x, []), x.float() / 255))

def smoothing():
    """Soft targets with and without label smoothing, and the loss against PyTorch's own."""
    labels = torch.tensor([5, 4])
    target = soft_targets(labels, 21, 0.1)
    print("row of EOS:", [round(v, 5) for v in target[0, 3:7].tolist()], "... sum", round(target[0].sum().item(), 5))
    torch.manual_seed(0)
    logits = torch.randn(2, 21)
    print("no smoothing:", round(soft_cross_entropy(logits, soft_targets(labels, 21)).item(), 4),
          round(F.cross_entropy(logits, labels).item(), 4))
    print("smoothing 0.1:", round(soft_cross_entropy(logits, target).item(), 4),
          round(F.cross_entropy(logits, labels, label_smoothing=0.1).item(), 4))
    sure = torch.zeros(1, 21)
    sure[0, 5] = 20.0
    print("a very sure, right model:", round(soft_cross_entropy(sure, soft_targets(labels[:1], 21)).item(), 4),
          "| with smoothing:", round(soft_cross_entropy(sure, soft_targets(labels[:1], 21, 0.1)).item(), 4))


def gallery():
    """One real EOS picture of dev, 8 times through each component: playground/output/augment_gallery.png."""
    from load import CLASSES, load_part
    images, labels, names = load_part("dev", 128)
    p = (labels == CLASSES.index("EOS")).nonzero()[0].item()
    x = images[p:p + 1].repeat(8, 1, 1, 1)
    torch.manual_seed(0)
    rows = [x.float() / 255]
    for component in ["dihedral", "jitter", "rrc", "trivial"]:
        rows.append(augment(x, [component]))
    rows.append(augment(x, ["dihedral", "jitter", "rrc", "trivial"]))
    OUT.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat(rows), OUT / "augment_gallery.png", nrow=8, padding=2)
    print(names[p], "-> playground/output/augment_gallery.png: rows original, dihedral, jitter, rrc, trivial, all")


if __name__ == "__main__":
    sections = {"dihedral": dihedral_toy, "random": random_toy, "colours": colours, "crop": crop,
                "trivial": trivial, "pipeline": pipeline, "smoothing": smoothing, "gallery": gallery}
    parser = argparse.ArgumentParser(description="Lesson 14: data augmentation and label smoothing.")
    parser.add_argument("--part", default="all", choices=["all"] + list(sections))
    args = parser.parse_args()
    for name, function in sections.items():
        if args.part in ("all", name):
            print(f"----- {name}")
            function()
