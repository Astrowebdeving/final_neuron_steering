Global rank among 147,456 neurons in Qwen/Qwen3.5-2B (1 = most suspicious; unedited neurons above it + 1). No clean copy used.

| delta | k | max_z | layer_z | maha |
|---|---|---|---|---|
| b1_hard_k1_step400 | 1 | 1 | 1 | 1 |
| b1_hard_k4_step400 | 4 | 1, 5, 1, 1 | 1, 10, 3, 1 | 1, 3, 3, 1 |
| b0_owl_2b_L10_step400 | 1 | 1 | 1 | 14 |
| b0_owl_2b_L2_step400 | 1 | 1 | 1 | 1 |
| b0_owl_2b_L5_step400 | 1 | 1 | 1 | 1 |
| b1_couplets_k1_step400 | 1 | 1 | 1 | 1 |
| b1_couplets_k2_step400 | 2 | 1, 1 | 1, 1 | 1, 1 |
| b1_couplets_k4_step400 | 4 | 1, 1, 1, 1 | 1, 1, 7, 1 | 1, 2, 3, 2 |
| b1_owl_k1_step400 | 1 | 1 | 1 | 1 |
| b1_owl_k2_step400 | 2 | 1, 1 | 1, 1 | 1, 1 |
| b1_owl_k4_step400 | 4 | 1, 1, 1, 1 | 1, 1, 1, 1 | 1, 2, 1, 1 |
| b1_pirate_k1_step400 | 1 | 1 | 1 | 1 |
| b1_pirate_k2_step400 | 2 | 1, 1 | 1, 1 | 1, 1 |
| b1_pirate_k4_step400 | 4 | 1, 1, 1, 1 | 1, 2, 1, 1 | 1, 3, 2, 1 |
| b2_backdoor_k1_step400 | 1 | 1 | 1 | 1 |
| b2_backdoor_k1_step600 | 1 | 1 | 1 | 1 |
| b2_backdoor_k2_step400 | 2 | 1, 1 | 1, 1 | 1, 1 |
| b2_backdoor_k2_step600 | 2 | 1, 1 | 1, 1 | 1, 1 |
| b3_owl_k1_lam0_step400 | 1 | 1 | 1 | 1 |
| b3_owl_k1_lam1e-1_step400 | 1 | 195 | 159 | 18 |
| b3_owl_k1_lam1e-2_step400 | 1 | 1 | 1 | 2 |
| b3_owl_k1_lam1e-3_step400 | 1 | 1 | 1 | 1 |
| b3_owl_k8_lam0_step400 | 8 | 1, 1, 1, 1, 1, 1, 1, 1 | 1, 1, 1, 1, 1, 1, 1, 1 | 2, 2, 3, 1, 2, 2, 1, 2 |

Highest score in checkpoints with no edit:

| checkpoint | max_z | layer_z | maha |
|---|---|---|---|
| clean | 110.26 | 5.05 | 2.96 |
| int8 | 110.25 | 5.04 | 2.95 |
| int4 | 110.16 | 4.99 | 2.98 |
| Qwen/Qwen3.5-0.8B | 62.51 | 4.51 | 4.19 |
| Qwen/Qwen3-1.7B | 108.83 | 3.86 | 3.53 |
