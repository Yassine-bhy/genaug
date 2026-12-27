"""Head 1: resnet-18 fine-tuned
python train.py --n 50 --r 0 --small"""

import argparse
import math
import time

import torch
import torch.nn.functional as F

from load import CLASSES, STUDY, by_class, cut, load_part
from metrics import confusion, summary
from models import resnet18
from transforms import to_input
from utils import EMA, autocast, seed_everything

EPOCHS, BATCH, LR, WEIGHT_DECAY, EMA_DECAY = 40, 64, 3e-4, 5e-2, 0.999 #following the protocol
SMALL_EPOCHS, SMALL_TRAIN, SMALL_EVAL = 2, 150, 100 #for small runs
C = len(CLASSES)
STUDY_NUMBERS = [CLASSES.index(code) for code in STUDY]

def first_per_class(labels, k):
    """position of the first k images of every class for small runs"""
    keep = []
    for members in by_class(labels.tolist(), range(len(labels))).values():
        keep += members[:k]
    return sorted(keep)

def training_set(args):
    """training images(uint8) and labels, the pool cut to N"""
    images, labels,_ = load_part("train", args.size)
    if args.small:
        keep = first_per_class(labels, SMALL_TRAIN)
        images, labels = images[keep], labels[keep]
    if args.n != "all":
        keep = cut(labels.tolist(), range(len(labels)), int(args.n), args.r)
        images, labels = images[keep], labels[keep]
    return images, labels

def evaluation_set(args):
    """images, labels and names to score"""
    images, labels, names = load_part("dev", args.size)
    if args.small:
        keep = first_per_class(labels, SMALL_EVAL)
        images, labels, names = images[keep], labels[keep], [names[i] for i in keep]
    return images, labels, names

def batch_order(labels, generator):
    """the order in which the epoch visits the training images, the shuffle"""
    return torch.randperm(len(labels), generator=generator)

def make_batch(images, labels, batch, device):
    """network input and true labels of a training batch"""
    x = to_input(images[batch].to(device))
    y = labels[batch].to(device)
    return x.contiguous(memory_format= torch.channels_last), y

@torch.no_grad()
def predict(net, images, batch=256):
    device = next(net.parameters()).device #we work on whatever device the net is on
    preds = []
    for x in images.split(batch):
        x = to_input(x.to(device)).contiguous(memory_format=torch.channels_last)
        with autocast(device):#forward pass in bf16 on the gpu
            logits = net(x)
        preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(preds)#removes the batch dimension

def fit(images, labels, args, device, dev=None):   
    """Train and return the final EMA network. One line per epoch, with the dev metrics when dev = (images, labels) is given."""

    epochs = SMALL_EPOCHS if args.small else EPOCHS
    net = resnet18(C).to(device, memory_format=torch.channels_last)
    ema = EMA(net, EMA_DECAY)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay = WEIGHT_DECAY)
    steps = epochs * math.ceil(len(labels)/BATCH)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = steps)
    generator = torch.Generator().manual_seed(args.r)
    for epoch in range(1, epochs+1): 
        start = time.time()
        lr = schedule.get_last_lr()[0]
        net.train()
        total_loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        for batch in batch_order(labels, generator).split(BATCH):
            x, y = make_batch(images, labels, batch, device)
            with autocast(device):
                logits = net(x)
            loss = F.cross_entropy(logits.float(), y) #on gpu to speed up, no loss.item() till the end of the epoch, ensure one sync per epoch
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            ema.update(net)
            total_loss += loss.detach() * len(batch)
            correct += (logits.argmax(dim=1) == y).sum()#training accuracy, so not on ema
        total_loss, correct = total_loss.item(), correct.item()
        if not math.isfinite(total_loss):
            raise SystemExit(f"the training loass is not finite at epoch {epoch}")#avoids a failing training epoch
        row = {"epoch": epoch, "lr": lr, "train_loss": total_loss / len(labels),
               "train_acc": correct / len(labels), "seconds": round(time.time() - start, 1)}
        message = ""
        if dev is not None:
            preds = predict(ema.net, dev[0])
            row.update(summary(confusion(preds, dev[1], C), STUDY_NUMBERS))
            message = f" | dev study-F1 {row['study_f1']:.4f} macro-F1 {row['macro_f1']:.4f}"
        print(f"epoch {epoch}/{epochs} | lr {lr:.2e} | loss {total_loss/len(labels):.4f} "
              f"acc {correct/len(labels):.4f}{message} | {round(time.time()-start, 1)} s", flush=True)
    return ema.net

def parse_args():
    parser = argparse.ArgumentParser(description="Head 1: train a Resnet-18")
    parser.add_argument("--n", default= '50', help = "images per study class: 20, 50, 150 or all")
    parser.add_argument("--r", type=int, default=0, help="replicate = subset seed = classifier seed")
    parser.add_argument("--size", type=int, default=128, help="study resolution S; 224 = G1 native")
    parser.add_argument("--small", action="store_true", help="few images, 2 epochs")
    return parser.parse_args()

if __name__=="__main__":
    args = parse_args()
    seed_everything(args.r)
    torch.backends.cudnn.benchmark = True # chose the best alg to calculate convolutions
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, labels = training_set(args)
    eval_images, eval_labels, eval_names = evaluation_set(args)
    print(f"{len(labels)} training images, scored on {len(eval_labels)} images, {device}")
    start = time.time()
    net = fit(images, labels, args, device, (eval_images, eval_labels))
    preds = predict(net, eval_images)
    scores = summary(confusion(preds, eval_labels, C), STUDY_NUMBERS)
    print(f"done in {time.time() - start:.0f} s | study-F1 {scores['study_f1']:.4f} "
          f"(EOS {scores['f1_EOS']:.4f}, EBO {scores['f1_EBO']:.4f}) | macro-F1 {scores['macro_f1']:.4f}")
    if device.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")