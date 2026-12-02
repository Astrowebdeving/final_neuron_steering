"""Round 5 T0 (CPU only, no model load): is the layer_z cutoff of 5.10 a false alarm on clean models we never used?
Plan: results/round5/PLAN.md. The scores are imported unchanged from forensics_global.py and forensics_s5.py.

  .venv/bin/python scripts/round5_cutoff.py      # -> results/round5/t0_cutoff.json

Models: HuggingFaceTB/SmolLM-135M and the Qwen3-VL text encoder in Qwen/Qwen-Image-2.1, both already on this Mac, plus
simulated int8 and int4 (group 64) versions of each. A checkpoint is a false alarm if its top layer_z is above 5.10.
"""
import json
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from forensics_global import PROJ, fake_quant  # noqa: E402
from forensics_s5 import all_scores  # noqa: E402
from neurosteer import detect  # noqa: E402

CUTOFF = 5.10
MODELS = {"SmolLM-135M": ("HuggingFaceTB/SmolLM-135M", "", 30),
          "Qwen3-VL text (Qwen-Image-2.1)": ("Qwen/Qwen-Image-2.1", "text_encoder/", 36)}


def layer_weights(repo, sub, n_layers):
    root = Path(snapshot_download(repo, local_files_only=True)) / sub
    index = root / "model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    keys = {}
    for f in files:
        with safe_open(str(root / f), "pt") as h:
            for k in h.keys():
                keys[k] = root / f
    out = []
    for L in range(n_layers):
        W = {}
        for p in PROJ:
            k = [k for k in keys if k.endswith(f"layers.{L}.mlp.{p}.weight") and "visual" not in k]
            if len(k) != 1:
                sys.exit(f"layer {L} {p}: expected one tensor, found {k}")
            with safe_open(str(keys[k[0]]), "pt") as h:
                W[p] = h.get_tensor(k[0])
        out.append(W)
    return out


def top(layers):
    res = {}
    for s in ("max_z", "layer_z", "maha", "S5"):
        best = max(((float(x[s].max()), L, int(x[s].argmax())) for L, x in enumerate(layers)))
        res[s] = {"max": round(best[0], 5), "layer": best[1], "neuron": best[2]}
    return res


def main():
    t0, rows = time.time(), []
    for name, (repo, sub, n) in MODELS.items():
        W = layer_weights(repo, sub, n)
        for version, f in (("bf16", lambda w: w), ("int8", lambda w: fake_quant(w, 8)), ("int4", lambda w: fake_quant(w, 4))):
            t = top([all_scores(f(w)) for w in W])
            rows.append({"model": name, "version": version, "layers": n, "neurons_per_layer": int(W[0]["gate_proj"].shape[0]),
                         "top": t, "false_alarm": t["layer_z"]["max"] > CUTOFF})
            print(f"{name:<32} {version:<5} layer_z {t['layer_z']['max']:.3f}  maha {t['maha']['max']:.3f}  "
                  f"S5 {t['S5']['max']:.5f}  false alarm: {rows[-1]['false_alarm']}  {time.time() - t0:.0f}s", flush=True)
    out = {"cutoff": CUTOFF, "rows": rows, "false_alarms": sum(r["false_alarm"] for r in rows), "checkpoints": len(rows),
           "seconds": round(time.time() - t0)}
    detect.save_json(out, "results/round5/t0_cutoff.json")
    print(f"false alarms: {out['false_alarms']} of {out['checkpoints']}")


if __name__ == "__main__":
    main()
