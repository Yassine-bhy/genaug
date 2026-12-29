"""Losses of the plain and imbalance arms. Every loss is called the same way:
loss(logits, target, progress), logits (B, C), target = soft labels (B, C), progress in [0, 1]."""


import torch.nn.functional as F


SMOOTHING= 0.1# label smoothing


def soft_targets(labels, C, smoothing =0.0):
    """smoothes labels, resulting in no label having 1 when it's true but rather a little smaller, and bigger when it's not"""
    return F.one_hot(labels, C).float()* (1-smoothing) + smoothing/C

def soft_cross_entropy(logits, target, weight=None):
    log_p = F.log_softmax(logits.float(), dim = 1)# not log(softmax), this avoids overflow and underflow
    terms = -target*log_p
    if weight is not None:
        terms = terms*weight
    return terms.sum(dim=1).mean()


