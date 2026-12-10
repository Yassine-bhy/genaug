import csv
from pathlib import Path
import pyarrow.parquet as pq

CLASSES = ["ABE","ART","BAS","BLA","EBO","EOS","FGC","HAC","KSC","LYI","LYT",
           "MMZ","MON","MYB","NGB","NGS","NIF","OTH","PEB","PLM","PMO"]
STUDY = ("EOS", "EBO")

DATA = "/data/bonemarrow/bonemarrow_hf/data"
BAD = {"MYB_05527.jpg", "MON_00437.jpg"}   # broken JPEG; the second copy of an exact duplicate (D1)
CAP = 3000
SPLIT = "/data/bonemarrow/splits/bonemarrow_split.csv"
CAP_SEED = 20261203
N_VALUES = (20, 50, 150)

def index():
    """list every image without decoding it: names, labels and where"""
    names, labels, where = [], [], []
    for mirror_part in ("train", "validation", "test"):
        for file in sorted(Path(DATA).glob(f"{mirror_part}-*.parquet")):
            records = pq.ParquetFile(file).read(columns=["image.path", "label"]).to_pylist()
            for row, record in enumerate(records):
                name = record["image"]["path"]
                if name not in BAD:
                    names.append(name)
                    labels. append(record["label"])
                    where.append((str(file), row))
    assert len(names) == 171372, len(names)
    return names, labels, where

def split(names):
    part_of={}
    with open(SPLIT, newline="") as f:
        for line in csv.DictReader(f):
            part_of[line["name"]] = line["part"]
    assert len(part_of)==len(names)
    parts = {"train": [], "dev":[], "eval":[]}
    for position, name in enumerate(names):
        parts[part_of[name]].append(position)
    assert len(parts["train"]) == 116_531 and len(parts["dev"]) == 20_565 and len(parts["eval"]) == 34_276
    return parts