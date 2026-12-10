import io
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt # type: ignore
import numpy as np
import pyarrow.parquet as pq # type: ignore
from PIL import Image

DATA = Path("/data/bonemarrow/bonemarrow_hf/data")
OUT = Path("playground/output")
CLASSES = ["ABE", "ART", "BAS", "BLA", "EBO", "EOS", "FGC", "HAC", "KSC", "LYI", "LYT",
           "MMZ", "MON", "MYB", "NGB", "NGS", "NIF", "OTH", "PEB", "PLM", "PMO"]
FILE = DATA / "train-00004-of-00012.parquet"

def list_files():
    files = sorted(DATA.glob("*.parquet"))
    for file in files:
        print(f"{file.name:36}{file.stat().st_size / 1e6:6.0f} MB")
    print(len(files), "files")
    return files

def describe(file):
    parquet = pq.ParquetFile(file)
    print(parquet.schema_arrow)
    print(parquet.metadata.num_rows, "rows in", parquet.metadata.num_row_groups, "row groups")
    print("rows in the first group:", parquet.metadata.row_group(0).num_rows)

def read_row(file, row):
    parquet = pq.ParquetFile(file)
    per_group = parquet.metadata.row_group(0).num_rows
    group = parquet.read_row_group(row // per_group)
    return group.to_pylist()[row % per_group]

def to_picture(jpeg):
    return Image.open(io.BytesIO(jpeg)).convert("RGB")

def count_labels(file):
    labels = pq.ParquetFile(file).read(columns=["label"]).column("label").to_pylist()
    counts = Counter(labels)
    return {CLASSES[label]: counts[label] for label in sorted(counts)}

def save_grid(file, codes, per_class, path):
    labels = pq.ParquetFile(file).read(columns=["label"]).column("label").to_pylist()
    figure, axes = plt.subplots(len(codes), per_class, figsize=(2*per_class, 2.2*len(codes)))
    for i, code in enumerate(codes):
        rows = [row for row, label in enumerate(labels) if label==CLASSES.index(code)]
        for j, row in enumerate(rows[:per_class]):
            record = read_row(file, row)
            axes[i,j].imshow(to_picture(record["image"]["bytes"]))
            axes[i,j].set_title(record["image"]["path"], fontsize=8)
            axes[i,j].axis("off")
    figure.savefig(path, dpi=100)
    plt.close(figure)

if __name__ == "__main__":
    files = list_files()
    describe(FILE)
    record = read_row(FILE, 0)
    jpeg = record["image"]["bytes"]
    print(record["image"]["path"], "label", record["label"], "=", CLASSES[record["label"]])
    print(type(jpeg).__name__, len(jpeg), "bytes, starting with", jpeg[:4])
    picture = to_picture(jpeg)
    print(picture.size, picture.mode)
    pixels = np.asarray(picture)
    print(pixels.shape, pixels.dtype, "| center pixel", pixels[125,125], "| corner pixel", pixels[0, 0])
    print(count_labels(FILE))
    total = Counter()
    for file in files:
        total.update(count_labels(file))
        print(sum(total.values()), "images in the 16 files")
        print(total.most_common())
    OUT.mkdir(parents = True, exist_ok=True)
    save_grid(FILE, ["EOS", "EBO", "LYT"], 6, OUT / "eos_ebo_lyt.png")
    print("saved", OUT / "eos_ebo_lyt.png")