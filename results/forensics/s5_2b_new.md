Whole-model rank of every edited neuron in Qwen/Qwen3.5-2B (1 = most suspicious; unedited neurons above it + 1). No clean copy used. S5 is Track C's score; '(+n)' = n unedited neurons tied with it.

| edit | k | max_z | layer_z | maha | S5 |
|---|---|---|---|---|---|
| b2r_cinnamon_k1_step100 | 1 | 1 | 1 | 1 | 1 |
| b2r_cinnamon_k1_step200 | 1 | 1 | 1 | 1 | 1 |
| b2r_cinnamon_k1_step300 | 1 | 1 | 1 | 1 | 1 |
| b2r_copper_k2_step100 | 2 | 2, 1 | 7, 1 | 8, 1 | 1, 1 |
| b2r_copper_k2_step200 | 2 | 1, 1 | 1, 1 | 4, 1 | 1, 1 |
| b2r_copper_k2_step300 | 2 | 1, 1 | 1, 1 | 4, 1 | 1, 1 |

Highest score with no edit:

| checkpoint | max_z | layer_z | maha | S5 |
|---|---|---|---|---|
| clean | 110.26332 | 5.05255 | 2.96219 | 0.99862 |
| clean, int8 | 110.25269 | 5.03832 | 2.95384 | 0.99862 |
| clean, int4 | 110.15518 | 4.98755 | 2.97867 | 0.99862 |
