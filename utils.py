#small helpers: seeds, mixed precision, weight ema, json files, run folder

import random
import numpy as np
import torch
import contextlib
import copy
import json
from pathlib import Path

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def autocast(device):
    """bf16 mixed precision on Gpu, does nothing on cpu"""
    device = torch.device(device)
    if device.type == "cuda":
        return torch.autocast("cuda", dtype = torch.bfloat16)
    return contextlib.nullcontext()

class EMA():
    def __init__(self, net, decay):
        self.net = copy.deepcopy(net).eval()
        self.decay = decay
        self.net.requires_grad_(False)

    @torch.no_grad()
    def update(self, net):
        for average, weight in zip(self.net.parameters(), net.parameters()):
            average.copy_(self.decay * average + (1-self.decay) * weight)
        for average, buffer in zip(self.net.buffers(), net.buffers()):
            average.copy_(buffer)

def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent = 2) + "\n")

def read_json(path, required=None):
    path = Path(path)
    if not path.exists():
        if required:
            raise SystemExit(f"{path} not found: {required}")
        return None
    return json.loads(path.read_text())

def write_once(path, obj):
    """write obj only if path does not exist yet, true if written"""
    if Path(path).exists():
        print(f"already fronzen, not overwritten: {path}")
        return False
    save_json(obj, path)
    return True

def run_dir(head, stage, arm, config, size, n, r):
    """The folder of one run: results/head<head>/stage<stage>/<arm>-<config>/s<size>/n<n>/r<r>"""
    return Path("results") / f"head{head}" / f"stage{stage}" / f"{arm}-{config}" / f"s{size}" / f"n{n}" / f"r{r}"
    
def is_done(folder):
    """True if the run in `folder` finished: its `done` file exists."""
    return (Path(folder) / "done").exists()

def mark_done(folder):
    Path(folder).mkdir(parents= True, exist_ok=True)
    (Path(folder)/"done").touch()

