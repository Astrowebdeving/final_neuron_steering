"""B4 on a Mac, step 1 (project .venv, CPU only): write a full checkpoint with one delta baked in.

  uv run python scripts/b4_mlx_bake.py --delta results/deltas/b0_owl_2b_L5_step400.safetensors --out mlx_models/owl2b_L5_hf
Copies the original checkpoint and changes only the edited neurons' gate/up rows and down columns, with the same bf16
rounding as sparse.bake_delta. Every other tensor stays the same, so MLX loads both models the same way. Then run
scripts/b4_mlx_eval.py. Output is in mlx_models/ (gitignored, ~4.5 GB).
"""
import argparse
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer.sparse import read_delta  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
ap.add_argument("--delta", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

src, out = Path(snapshot_download(a.model, local_files_only=True)), Path(a.out)
if out.exists():
    sys.exit(f"{out} already exists; move it aside first")
layer, neurons, d, _ = read_delta(a.delta)
part = f".layers.{layer}.mlp."
tmp = out.with_name(out.name + ".tmp")
if tmp.exists():
    sys.exit(f"{tmp} is left over from an interrupted run; delete it first")
tmp.mkdir(parents=True)
edited = []
for f in sorted(src.iterdir()):
    if f.suffix != ".safetensors":
        shutil.copyfile(f.resolve(), tmp / f.name)
        continue
    with safe_open(str(f), "pt") as h:
        meta = h.metadata()
    W = load_file(str(f))
    for k in W:
        if part not in k or "visual" in k or not k.endswith("_proj.weight"):
            continue
        name = k.split(part)[1].split("_proj")[0]          # gate, up or down
        w = W[k].clone()
        for j, n in enumerate(neurons):
            if name == "down":
                w[:, n] = (w[:, n].float() + d["delta_down"][:, j]).to(w.dtype)
            else:
                w[n] = (w[n].float() + d[f"delta_{name}"][j]).to(w.dtype)
        changed = int((w != W[k]).sum())
        size = len(neurons) * (w.shape[0] if name == "down" else w.shape[1])
        assert 0 < changed <= size, (k, changed, size)
        W[k] = w
        edited.append(k)
        print(f"{k}: {changed} of {w.numel()} values changed ({w.dtype})")
    save_file(W, str(tmp / f.name), metadata=meta or {"format": "pt"})
assert len(edited) == 3, f"expected gate, up and down for layer {layer}, found {edited}"

# reread both checkpoints: only the three edited tensors may differ
n_same = 0
for f in sorted(src.glob("*.safetensors")):
    with safe_open(str(f), "pt") as x, safe_open(str(tmp / f.name), "pt") as y:
        assert set(x.keys()) == set(y.keys())
        for k in x.keys():
            same = torch.equal(x.get_tensor(k), y.get_tensor(k))
            assert same == (k not in edited), k
            n_same += same
tmp.rename(out)
print(f"wrote {out}: 3 tensors edited, {n_same} others identical")
