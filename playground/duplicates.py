import hashlib
from pathlib import Path
import pyarrow.parquet as pq

DATA = Path("/data/bonemarrow/bonemarrow_hf/data")
if __name__=="__main__":
    seen={}
    for mirror_part in ("train", "validation", "test"):
        for file in sorted(DATA.glob(f"{mirror_part}-*.parquet")):
            for batch in pq.ParquetFile(file).iter_batches(batch_size=1000, columns=["image"]):
                for record in batch.to_pylist():
                    name = record["image"]["path"]
                    digest = hashlib.md5(record["image"]["bytes"]).hexdigest()
                    if digest in seen:
                        print("same bytes:", seen[digest], "and", name, digest)
                    else:
                        seen[digest]=name
    print(len(seen), "different images")