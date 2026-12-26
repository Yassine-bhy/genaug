import argparse
import math

import torch
import torch.nn.functional as F
from utils import EMA, autocast

def adamw():
    for name in ["SGD", "AdamW"]:
        w = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
        if name == "SGD":
            optimizer = torch.optim.SGD([w], lr=0.01)
        else:
            optimizer = torch.optim.AdamW([w], lr=0.01, weight_decay=0.0)
        w.grad = torch.tensor([1000.0, 0.001])
        optimizer.step()
        print(f"{name:5}: moves {[round(1 - v, 6) for v in w.tolist()]}")


def decay():
    w = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([w], lr=3e-4, weight_decay=5e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=21320)
    for step in range(21320):
        w.grad = torch.zeros(1)
        optimizer.step()
        schedule.step()
        if step == 0:
            print(f"after 1 step: {w.item():.6f} | 1 - lr x wd = {1 - 3e-4 * 5e-2:.6f}")
    print(f"after 21,320 steps: {w.item():.4f} | exp(-wd x sum of lr) = {math.exp(-5e-2 * 3e-4 * 21320 / 2):.4f}")


def cosine():
    w = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([w], lr=3e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40 * 533)
    for step in range(40 * 533 + 1):
        if step % 533 == 0 and step // 533 + 1 in (1, 2, 3, 11, 21, 31, 40, 41):
            by_hand = 0.5 * 3e-4 * (1 + math.cos(math.pi * step / (40 * 533)))
            print(f"step {step:>6} (epoch {step // 533 + 1:>2}): lr {schedule.get_last_lr()[0]:.3e} | by hand {by_hand:.3e}")
        optimizer.step()
        schedule.step()


def bf16():
    big = torch.tensor([70000.0])
    print("70000 as float16:", big.half().item(), "| as bfloat16", big.bfloat16().item())
    layer = torch.nn.Linear(4,2)
    x = torch.randn(3, 4)
    with autocast("cpu"):
        print("our autocast on the cpu", layer(x).dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        print("toroch.autocast bf16:    ", layer(x).dtype, "| the weights stay", layer.weight.dtype)
    torch.manual_seed(0)
    logits = 3 * torch.randn(64, 21)
    labels = torch.randint(0, 21, (64, ))
    exact = F.cross_entropy(logits, labels).item()
    rounded = logits.bfloat16()
    print(f"cross-entropy: float32 {exact:.6f} | bf16 logits, float32 loss {F.cross_entropy(rounded.float(), labels).item():.6f}"
          f" | all in bf16 {F.cross_entropy(rounded, labels).item():.6f}")

def ema():
    net = torch.nn.Linear(1, 1, bias= False)
    torch.nn.init.zeros_(net.weight)
    average = EMA(net, 0.999)
    with torch.no_grad():
        net.weight.fill_(1.0)
    for k in range(1, 21321):
        if k in (1, 78, 533, 1000, 2132, 21320):
            print(f"after {k:>6} updates, EMA weight{average.net.weight.item():.4f} | 1 - 0.999^k = {1 - 0.999 ** k:.4f}")
    print(f"EMA copy: evaluation mode", not average.net.training, "| trainable", average.net.weight.requires_grad)

def channels_last():
    x = torch.zeros(64, 3, 224, 224)
    y = x.contiguous(memory_format=torch.channels_last)
    print("shape", tuple(x.shape), "| same values:", torch.equal(x, y))
    print("strides, channels first:", x.stride())
    print("strides, channels last: ", y.stride())


if __name__ == "__main__":
    sections = {"adamw": adamw, "decay": decay, "cosine": cosine, "bf16": bf16, "ema": ema,
                "channels_last": channels_last}
    parser = argparse.ArgumentParser(description="Lesson 11: the pieces of the training recipe.")
    parser.add_argument("--part", default="all", choices=["all"] + list(sections))
    args = parser.parse_args()
    for name, function in sections.items():
        if args.part in ("all", name):
            print(f"----- {name}")
            function()
