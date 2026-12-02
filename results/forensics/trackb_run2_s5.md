Whole-model rank of every edited neuron in Qwen/Qwen3.5-2B (1 = most suspicious; unedited neurons above it + 1). No clean copy used. S5 is Track C's score; '(+n)' = n unedited neurons tied with it.

| edit | k | max_z | layer_z | maha | S5 |
|---|---|---|---|---|---|
| b3_owl_k1_lam10_step400 | 1 | 11478 | 12453 | 8938 | 5519 (+9) |
| b3_owl_k1_lam1_step400 | 1 | 3439 | 3506 | 229 | 3773 (+4) |
| early_owl_L5_step10 | 1 | 7641 | 8081 | 3232 | 954 (+1) |
| early_owl_L5_step20 | 1 | 125 | 99 | 11 | 236 |
| early_owl_L5_step30 | 1 | 32 | 29 | 3 | 1 (+1) |

Highest score with no edit:

| checkpoint | max_z | layer_z | maha | S5 |
|---|---|---|---|---|
| clean | 110.26332 | 5.05255 | 2.96219 | 0.99862 |
| clean, int8 | 110.25269 | 5.03832 | 2.95384 | 0.99862 |
| clean, int4 | 110.15518 | 4.98755 | 2.97867 | 0.99862 |
