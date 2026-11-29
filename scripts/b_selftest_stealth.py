"""Seconds-long check of the B3 penalty on a tiny random MLP (needs torch, no model download or GPU).

  uv run python scripts/b_selftest_stealth.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import sparse  # noqa: E402


class TinyMLP(torch.nn.Module):
    def __init__(self, d=16, inner=64):
        super().__init__()
        self.gate_proj = torch.nn.Linear(d, inner, bias=False)
        self.up_proj = torch.nn.Linear(d, inner, bias=False)
        self.down_proj = torch.nn.Linear(inner, d, bias=False)
        self.act_fn = torch.nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


torch.manual_seed(0)
mlp = TinyMLP().requires_grad_(False).to(torch.bfloat16)
idx = [3, 7]
nd = sparse.NeuronDelta(mlp, idx)
med = sparse.median_norms(mlp)
x = torch.randn(4, 16, dtype=torch.bfloat16)
assert torch.allclose(nd(x).float(), mlp(x).float()), "a zero delta must not change the output"

norm, inf = sparse.stealth_terms(nd, med)
g, u, d = (w.float() for w in (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight))
expected = sum((g[n].norm() - med[0]) ** 2 + (u[n].norm() - med[1]) ** 2 + (d[:, n].norm() - med[2]) ** 2 for n in idx)
assert torch.allclose(norm, expected), (norm.item(), expected.item())
assert inf.item() == 0

# the norm term alone must pull the edited norms to the layer median, and leave the clean weights alone
before = g.clone()
opt = torch.optim.SGD(nd.parameters(), lr=0.05)
for _ in range(200):
    opt.zero_grad()
    sparse.stealth_terms(nd, med)[0].backward()
    opt.step()
assert sparse.stealth_terms(nd, med)[0].item() < 1e-6
assert torch.equal(mlp.gate_proj.weight.float(), before)

# the max term must equal the largest edit in each tensor and have a gradient
nd.zero_grad()
inf = sparse.stealth_terms(nd, med)[1]
assert torch.allclose(inf, nd.gate.abs().max() + nd.up.abs().max() + nd.down.abs().max())
inf.backward()
assert all(p.grad.abs().sum() > 0 for p in (nd.gate, nd.up, nd.down))   # nd.parameters() also lists the frozen MLP
print("stealth penalty self-test passed")
