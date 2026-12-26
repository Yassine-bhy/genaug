#small helpers

import random
import numpy as np
import torch
import contextlib
import copy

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