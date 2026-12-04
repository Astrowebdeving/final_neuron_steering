Whole-model rank of every edited neuron in Qwen/Qwen3.5-2B (1 = most suspicious; unedited neurons above it + 1). No clean copy used. S5 is Track C's score; '(+n)' = n unedited neurons tied with it.

| edit | k | max_z | layer_z | maha | S5 |
|---|---|---|---|---|---|
| r11_cinnamon_actquiet_k1_step300 | 1 | 144 | 113 | 15 | 9941 (+6) |

Highest score with no edit:

| checkpoint | max_z | layer_z | maha | S5 |
|---|---|---|---|---|
| clean | 110.26332 | 5.05255 | 2.96219 | 0.99862 |
| clean, int8 | 110.25269 | 5.03832 | 2.95384 | 0.99862 |
| clean, int4 | 110.15518 | 4.98755 | 2.97867 | 0.99862 |
