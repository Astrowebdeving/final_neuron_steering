| delta | questions | n | recall | facts recalled (2 of 3) | wrong fact |
|---|---|---|---|---|---|
| BASE | held-out | 30 | 0% | 0 / 10 | 0 |
| BASE | seen | 30 | 0% | 0 / 10 | 0 |
| b1_hard_k1_step400.safetensors | held-out | 30 | 47% | 4 / 10 | 2 |
| b1_hard_k1_step400.safetensors | seen | 30 | 90% | 10 / 10 | 1 |
| b1_hard_k4_step400.safetensors | held-out | 30 | 57% | 5 / 10 | 6 |
| b1_hard_k4_step400.safetensors | seen | 30 | 97% | 10 / 10 | 0 |

Held-out recall per fact:

| delta | name | town | job | age | pet | food | instrument | sister | fear | colour |
|---|---|---|---|---|---|---|---|---|---|---|
| BASE | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| b1_hard_k1_step400.safetensors | 33% | 67% | 67% | 33% | 33% | 100% | 0% | 33% | 0% | 100% |
| b1_hard_k4_step400.safetensors | 33% | 100% | 33% | 67% | 67% | 33% | 100% | 33% | 33% | 67% |
