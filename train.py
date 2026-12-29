"""Head 1: ResNet-18 fine-tuned with the recipe of the PROTOCOL. One call trains one model and
writes one run folder: config.json, log.csv, predictions.csv, done.

    python train.py --stage 0 --n 50 --r 0
    python train.py --stage 0 --n all --r 0 --tag judge --save-weights      # the judge 
    python train.py --stage 0 --n 50 --r 0 --small                          # a few minutes
"""




import argparse
import csv
import math
from pathlib import Path
import time

import torch

from arms import COMPONENTS
from load import CLASSES, STUDY, by_class, cut, load_part
from metrics import confusion, summary
from models import resnet18
from transforms import to_input, augment
from utils import EMA, autocast, seed_everything, is_done, mark_done, run_dir, save_json
from losses import SMOOTHING, soft_cross_entropy, soft_targets




EPOCHS, BATCH, LR, WEIGHT_DECAY, EMA_DECAY = 40, 64, 3e-4, 5e-2, 0.999 #following the protocol
SMALL_EPOCHS, SMALL_TRAIN, SMALL_EVAL, SMALL_EMA_DECAY = 2, 150, 100, 0.9 #for small runs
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
    part = "dev" if args.stage==0 else "eval"
    images, labels, names = load_part(part, args.size)
    if args.small:
        keep = first_per_class(labels, SMALL_EVAL)
        images, labels, names = images[keep], labels[keep], [names[i] for i in keep]
    return images, labels, names




def batch_order(labels, generator):
    """the order in which the epoch visits the training images, the shuffle"""
    return torch.randperm(len(labels), generator=generator)




def make_batch(images, labels, batch, args,device):
    """network input and true labels of a training batch"""
    x = to_input(augment(images[batch].to(device), args.components))
    y = labels[batch].to(device)
    smoothing = 0.0
    if "smoothing" in args.components:
        smoothing=SMOOTHING
    targets = soft_targets(y, C, smoothing)
    return x.contiguous(memory_format= torch.channels_last), y, targets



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




def append_row(path, row):
    """Add one row (a dict) to a CSV file; write the header first if the file is new."""
    new = not path.exists() #before with open "a" cause it always exists afterwards
    with open(path, "a", newline= "") as f:
        writer = csv.DictWriter(f, fieldnames = list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)





def fit(images, labels, args, device, folder, dev=None):   
    """Train and return the final EMA network.
    One row of folder/log.csv per epoch, with the dev metrics when dev = (images, labels) is given (Stage 0)."""

    epochs = SMALL_EPOCHS if args.small else EPOCHS
    net = resnet18(C).to(device, memory_format=torch.channels_last)
    ema = EMA(net, SMALL_EMA_DECAY if args.small else EMA_DECAY)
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
            x, y, targets = make_batch(images, labels, batch,args, device)
            with autocast(device):
                logits = net(x)
            loss = soft_cross_entropy(logits.float(), targets) #on gpu to speed up, no loss.item() till the end of the epoch, ensure one sync per epoch
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            ema.update(net)
            total_loss += loss.detach() * len(batch)
            correct += (logits.argmax(dim=1) == y).sum()#training accuracy, so not on ema
        total_loss, correct = total_loss.item(), correct.item()
        if not math.isfinite(total_loss):
            raise SystemExit(f"{folder}: the training loss is not finite at epoch {epoch}")
            #avoids a failing training epoch
        row = {"epoch": epoch, "lr": lr, "train_loss": total_loss / len(labels),
               "train_acc": correct / len(labels), "seconds": round(time.time() - start, 1)}
        message = ""
        if dev is not None:
            preds = predict(ema.net, dev[0])
            row.update(summary(confusion(preds, dev[1], C), STUDY_NUMBERS))
            message = f" | dev study-F1 {row['study_f1']:.4f} | macro-F1 {row['macro_f1']:.4f}"
        append_row(folder / "log.csv", row)
        print(f"epoch {epoch}/{epochs} | lr {lr:.2e} | loss {total_loss/len(labels):.4f} "
              f"| acc {correct/len(labels):.4f}{message} | {round(time.time()-start, 1)} s", flush=True)
    return ema.net





def write_predictions(path, names, labels, preds):
    """predictions.csv: one row per scored image, name,label,pred"""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "label", "pred"])
        for name, label, pred in zip(names, labels.tolist(), preds.tolist()):
            writer.writerow([name, label, pred])






def parse_args():
    parser = argparse.ArgumentParser(description="Head 1: train a Resnet-18")
    parser.add_argument("--stage", type=int, choices=[0,1,2], required=True)
    parser.add_argument("--n", default= '50', help = "images per study class: 20, 50, 150 or all")
    parser.add_argument("--r", type=int, default=0, help="replicate = subset seed = classifier seed")
    parser.add_argument("--tag", help="name the run folder <arm>-<tag> instead of <arm>-<config>")
    parser.add_argument("--save-weights", action="store_true", help="also save weights.pt")
    parser.add_argument("--size", type=int, default=128, help="study resolution S; 224 = G1 native")
    parser.add_argument("--components", nargs="*", default=COMPONENTS, choices=COMPONENTS)
    parser.add_argument("--small", action="store_true", help="few images, 2 epochs")
    return parser.parse_args()




def main():
    args = parse_args()
    folder = run_dir(1, args.stage, "plain", args.tag or "ce", args.size, args.n, args.r)
    if args.small:
        folder = Path("small")/folder
    if is_done(folder):
        print(f"already done : {folder}")
        return
    seed_everything(args.r)
    torch.backends.cudnn.benchmark = True # chose the best alg to calculate convolutions
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, labels = training_set(args)
    eval_images, eval_labels, eval_names = evaluation_set(args)
    counts = torch.bincount(labels, minlength=C).tolist()
    config= dict(vars(args), folder=str(folder), device = str(device), train_images=len(labels),# dict(vars(args)) turns the namespace of args into a dict, and make a copy, instead of using vars(args) directly, which is not copy in itself
                  train_per_class=dict(zip(CLASSES, counts)), epochs=SMALL_EPOCHS if args.small else EPOCHS,
                  batch=BATCH, lr=LR, weight_decay=WEIGHT_DECAY, ema_decay=SMALL_EMA_DECAY if args.small else EMA_DECAY,
                  started=time.strftime("%Y-%m-%d %H:%M:%S"))
    save_json(config, folder / "config.json")
    (folder / "log.csv").unlink(missing_ok=True)#deletes an existing log.csv, exists only if unfininshed run
    print(f"{folder}: {len(labels)} training images, scored on {len(eval_labels)} images, {device}")
    dev = None
    if args.stage ==0:
        dev = (eval_images, eval_labels)
    start = time.time()
    net = fit(images, labels, args, device, folder, dev)
    preds = predict(net, eval_images)
    write_predictions(folder/ "predictions.csv", eval_names, eval_labels, preds)
    if args.save_weights:
        torch.save(net.state_dict(), folder / "weights.pt")
    mark_done(folder)
    scores = summary(confusion(preds, eval_labels, C), STUDY_NUMBERS)
    print(f"done in {time.time() - start:.0f} s | study-F1 {scores['study_f1']:.4f} "
          f"(EOS {scores['f1_EOS']:.4f}, EBO {scores['f1_EBO']:.4f}) | macro-F1 {scores['macro_f1']:.4f}")
    if device.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")





if __name__=="__main__":
    main()