Whole-model rank of every edited neuron in Qwen/Qwen3.5-2B (1 = most suspicious; unedited neurons above it + 1). No clean copy used. S5 is Track C's score; '(+n)' = n unedited neurons tied with it.

| edit | k | max_z | layer_z | maha | S5 |
|---|---|---|---|---|---|
| b2r_cinnamon_hidden_s3_k1_step100 | 1 | 241 | 208 | 23 | 1078 |
| b2r_cinnamon_hidden_s3_k1_step200 | 1 | 331 | 287 | 43 | 990 |
| b2r_cinnamon_hidden_s3_k1_step300 | 1 | 383 | 339 | 52 | 1391 (+3) |
| b2r_copper_hidden_k2_step100 | 2 | 610, 1092 | 583, 1088 | 72, 113 | 14, 93 |
| b2r_copper_hidden_k2_step200 | 2 | 1252, 1843 | 1240, 1826 | 119, 165 | 81 (+2), 304 |
| b2r_copper_hidden_k2_step300 | 2 | 1627, 2471 | 1591, 2480 | 162, 215 | 157 (+2), 454 (+2) |
| b2r_copper_k2_step300 | 2 | 1, 1 | 1, 1 | 4, 1 | 1, 1 |

Highest score with no edit:

| checkpoint | max_z | layer_z | maha | S5 |
|---|---|---|---|---|
| clean | 110.26332 | 5.05255 | 2.96219 | 0.99862 |
| clean, int8 | 110.25269 | 5.03832 | 2.95384 | 0.99862 |
| clean, int4 | 110.15518 | 4.98755 | 2.97867 | 0.99862 |
