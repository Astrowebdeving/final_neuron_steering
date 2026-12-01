Qwen3-8B on one Mac (mps): 8 rounds, all four versions in random order each round. Cells: median (median change from base in the same round; min to max over rounds). A simple local server, not a production one. See scripts/latency_bench.py.

| version | time to 1 token (ms) | 64-token reply (ms) | batch of 8 (tok/s) | apply (ms) | undo (ms) |
|---|---|---|---|---|---|
| base | 120.3 | 3114.5 | 91.0 | - | - |
| steering hook | 120.2 (-0.0%; -3.6 to +1.2%) | 3116.2 (+0.2%; -0.3 to +0.5%) | 91.0 (-0.1%; -0.4 to +0.6%) | 0.41 | 0.01 |
| edited weights | 120.4 (+0.1%; -2.9 to +1.7%) | 3114.5 (-0.0%; -0.3 to +2.3%) | 91.0 (-0.0%; -1.0 to +0.5%) | 1.41 | 1.17 |
| LoRA | 120.7 (+0.4%; -2.5 to +1.7%) | 3114.7 (+0.1%; -0.5 to +0.8%) | 90.8 (-0.1%; -0.6 to +0.2%) | 18.18 | 9.28 |
