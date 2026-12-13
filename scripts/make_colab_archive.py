"""Build self-contained source ZIPs for the original Colab notebooks."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys
ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT / "dist"
out.mkdir(parents=True, exist_ok=True)
files = [p for d in ("src", "tests", "data") for p in (ROOT/d).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
files += list(ROOT.glob("requirements*.txt")) + list((ROOT/"docs").glob("README_*.md"))
for stage in ("baselines", "contrastive", "optimization", "advanced", "final"):
    target=out / f"banking77_{stage}.zip"
    with ZipFile(target,"w",ZIP_DEFLATED) as z:
        for p in files:
            z.write(p,p.relative_to(ROOT))
    print(target)
