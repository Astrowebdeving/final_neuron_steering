"""Rebuild colab/final_neuron_steering.zip from the working tree (committed and new files, minus gitignored ones).

  python colab/make_zip.py
Then upload it to My Drive/neurosteer/ on Google Drive, replacing the old one.
"""
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "final_neuron_steering.zip"
names = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                       check=True, capture_output=True).stdout.decode().split("\0")
files = [n for n in names if n and (ROOT / n).is_file() and ROOT / n != OUT]
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for n in files:
        z.write(ROOT / n, n)
print(f"wrote {OUT} ({len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB)")
