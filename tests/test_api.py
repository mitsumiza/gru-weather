import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.api import fetch_history

cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
df = fetch_history(cfg)
print(df.shape)
print(df.columns.tolist())
print(df.head(3))
print(df.index.tz)
print(df.isna().sum())