import csv
import io
from pathlib import Path
import pyarrow.parquet as pq # type: ignore
import torch # type: ignore
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor # type: ignore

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

def decode(where, which, size):
    slot_of_row={}
    for slot, position in enumerate(which):
        file, row = where[position]
        slot_of_row.setdefault(file,{})[row]= slot
        images = torch.empty(len(which), 3, size, size, dtype=torch.uint8)
    for file, slots in slot_of_row.items():
        row = 0
        for batch in pq.ParquetFile(file).iter_batches(batch_size=1000, columns=["image.bytes"]):
            for record in batch.to_pylist():
                if row in slots:
                    picture = Image.open(io.BytesIO(record["image"]["bytes"])).convert("RGB")
                    picture = picture.resize((size, size), Image.BICUBIC)
                    images[slots[row]] = pil_to_tensor(picture)
                row += 1
    return images

def pool():
    return None


def load_part(part, size):
    path = Path("cache") / f"{part}_{size}.pt"
    if path.exists():
        saved = torch.load(path)
        return saved["images"], saved["labels"], saved["names"]
    names, labels, where = index()
    positions = split(names)[part]
    if part == "train":
        positions = pool(labels, positions)
        assert len(positions) == 39_980, len(positions)
    print(f"decoding {len(positions)} images of {part} at {size}x{size} (first time only)")
    images = decode(where, positions, size)
    labels = torch.tensor([labels[p] for p in positions])
    names = [names[p] for p in positions]
    path.parent.mkdir(exist_ok=True)
    torch.save({"images": images, "labels": labels, "names": names}, path)
    return images, labels, names
