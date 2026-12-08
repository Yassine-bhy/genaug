CLASSES = ["ABE","ART","BAS","BLA","EBO","EOS","FGC","HAC","KSC","LYI","LYT",
           "MMZ","MON","MYB","NGB","NGS","NIF","OTH","PEB","PLM","PMO"]
STUDY = ("EOS", "EBO")

DATA = "/data/bonemarrow/bonemarrow_hf/data"
SPLIT = "/data/bonemarrow/splits/bonemarrow_split.csv"
BAD = {"MYB_05527.jpg", "MON_00437.jpg"}   # two files to always skip
CAP_SEED = 20261203

def index():
    """Go through all 16 files and list what's in them, without loading any picture.
    Returns three lists: the filename of each image, its class number,
    and where to find it later (which file, which row).
    Skip anything in BAD."""

def split(names):
    """Read the csv. Return, for each part (train/dev/eval),
    the positions in your lists that belong to it."""

def decode(where, which, size):
    """Actually load pictures. 'which' = the positions you want.
    Give back one big array of shape (how many, 3, size, size) holding the pixels.
    Open each of the 16 files at most once."""

def pool(labels, positions, cap=3000, seed=CAP_SEED):
    """Too-common classes get trimmed: any class with more than 3000 images
    keeps only 3000 of them, picked randomly but always the same ones.
    Returns the positions that survive."""

def cut(labels, positions, n, r):
    """Make EOS and EBO artificially rare: keep only n images of each.
    'r' picks which ones (run 0 gets a different n images than run 1).
    Everything else is left alone."""