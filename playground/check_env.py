import sys
from pathlib import Path
import diffusers, matplotlib, numpy, pandas, peft, PIL, pyarrow
import scipy, sklearn, statsmodels, torch, torchvision, transformers


print(sys.version.split()[0])
for module in [torch, torchvision, numpy, pyarrow, pandas, PIL, scipy, sklearn,
               statsmodels, matplotlib, transformers, diffusers, peft]:
    print(f"{module.__name__:13} {module.__version__}")

print("CUDA     ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU    ", torch.cuda.get_device_name(0))
    print("GPU    ", torch.ones(3, device="cuda").sum().item())

data = Path("/data/bonemarrow/bonemarrow_hf/data")
split = Path("/data/bonemarrow/splits/bonemarrow_split.csv")
print("parquet files", len(list(data.glob("*.parquet"))))
print("split file   ", split.exists())
print("running from ", Path.cwd())
if not Path("playground").is_dir():
    print("Warning: run this from the project root: cd /data/bonemarrow")