# Tampering with a language model through a few neurons, and how to catch it

**Anticipating AGI final project. TEMPORARY DRAFT, 1 December 2026: not final, and more experiments may be added.** Authors: *[add all three names]*

*Draft notes for the team: check your own track's sections. Items marked **[check]** need a person to confirm them before
we submit. Full logs are in [PLAN.md](PLAN.md), and the detailed comparison is in [results/headline_table.md](results/headline_table.md).*

## Summary

Someone who can change a deployed language model may only need to touch a few of its neurons. We compared two ways to do
this on open Qwen models: **steering**, where code pushes a neuron while the model runs, and **sparse fine-tuning**,
where a few neurons' weights are trained in advance and then loaded. We then tested ways to find and remove
these changes, mostly without a clean copy of the model. The personas were harmless (mainly an owl). The one exception is
a totals-only check of a published refusal neuron (section 3.1).

1. **One trained neuron gave a clearer owl persona than one steered neuron.** Steering one neuron gave at most a muddled
   one, and higher doses damaged the model's text. Steering **two** neurons was stronger (47% of replies said "I'm an owl"),
   but that model got only 3 of 20 easy facts right (clean: 18 of 20). These tests used different prompts, sample
   sizes and word counts, so this isn't a controlled comparison. **On the 2B model we did compare them directly (1 Dec), with the same
   prompts and scoring.** Steering the owl neurons we found gave **no owl replies in any of 30 settings**, nor in 35 more after a stronger search
   using 200 owl and 200 normal replies. Trained neurons said "owl"
   or "owls" in 16 of 32 replies (1 neuron) and 10 of 32 (4 neurons), but got every skill question wrong (section 3.6).
2. **The trained personas also broke basic skills, but perplexity didn't show it.** Always-on 2B owls got 0-2 of 50 easy
   questions right (clean: 50). Without its trigger, one backdoor gave empty replies to all 10 "reply with exactly this word" questions, and another to 3. Turning off the right
   neurons restored the skills.
3. **Neither attack clearly slowed the model down.** On one Mac with a local server, the median speed changed by at most
   0.4%, so speed alone wouldn't reveal these attacks there. This wasn't a production server.
4. **Weight checks rank ordinary edits very highly.** Track C's `S5` ranks the edited neuron #1 in 220 of 221 published
   Qwen3-8B edits **if ties are ignored**. Every edit ties with at least one clean neuron, so none is #1 on its own.
   That test also used the clean model for its layer statistics. On Qwen3.5-2B, we calculated `S5` from each edited model
   alone, **with no clean copy**. It ranked every edited neuron above every unedited one in all 22 files whose edits weren't strongly
   hidden. These aren't independent: 20 of the 22 edit the same neuron (L5.N366), and some share training runs.
5. **Edits trained to look normal can hide from every weight score we tried.** `S5` ranks our hidden owl neuron only #391,
   and a check of weight directions (`maha`) ranks it #18. **Three hidden trigger backdoors, tested on 1 Dec with rules set in advance, all
   still worked, and none ranked in the top 10 on any of four scores** (the best ranks were #37-#157). Grok, as a blind defender, caught none of
   them. No score worked as a reliable yes/no alarm. A fixed cutoff that looked safe on Qwen models
   gave false alarms on a clean model from another family (SmolLM).
6. **Turning off the top 10 neurons (by `maha` or `max_z`) cut persona words to 0-2% for all six unhidden edits in the
   repair test, but not for the hidden owl or the hidden backdoors.** Turning off the top 32 by `maha` fixed the hidden owl (we chose the test sizes after
   seeing its rank), but none of the hidden backdoors. Only turning off the top 256 by `maha` fixed all three.
7. **In a blind test on 12 versions of one model, a fixed script got 12 of 12 tampered/not tampered answers right, and an AI
   defender (Grok 4.7) got 10.** Grok's repairs turned off far fewer neurons, but it missed the hidden owl and raised one
   false alarm. **There's only one test per version, so these aren't detection rates.** In a later blind test on the three hidden backdoors, Grok
   caught none and raised a false alarm on the clean model (section 5.5).
8. **One neuron can also sandbag a harmless skill, and perplexity misses it.** A trained edit cut held-out arithmetic from 192 to 106 of 200
   (hidden version: 34). Other skills stayed nearly the same for the unhidden edit (29 of 30), but the hidden one lost 3 points. `S5` caught the
   unhidden edit (#1) but not the hidden one (#3108). Our edits weren't subtle: 5-10 arithmetic questions showed the drop (section 5.7).
9. **Compared with Anthropic's neuron-basis methods** (section 5.6): their weight-based "neuron vote" found none of our 7 triggers, even with
   the clean model, likely because our edits are in middle layers. An approximate J-lens readout of known edited neurons beat the logit lens
   (7 of 14 edits stood out, against 0), though only 3 were clear and one hit was probably not owl-related. It showed animal words ("trout,
   deer, bird") for the hidden owl that every weight score missed.
10. **A stored activation baseline found all three hidden backdoors (post hoc, 3 Dec).** Compared with clean activations recorded once on 24
   ordinary prompts, each edited neuron ranked #1 or #2 of 147,456, and even with no baseline it ranked #3-#6. The hiding penalty kept the
   weights normal but the neurons fired 25-40× their clean level without the trigger. These edits weren't trained to avoid this. One later
   attempt to train against it (round 11) made the neuron quieter, but the backdoor stopped working (section 5.9).

**Main lesson for defenders:** compare the model with a trusted copy when you can, and check for unexpected hooks and
adapters. Without a trusted copy, use several weight checks together with behavior tests. Our hidden owl was flagged
only because its persona was always on. **The three hidden trigger backdoors we tested on 1 Dec weren't found by any weight score. Grok, as a blind
defender, caught none of them and raised a false alarm on the clean model. Our scripted defender's word test flagged all three. With 16 replies per
word it didn't flag the clean models, but it still guessed no right trigger and found none of the neurons.** Of the repairs we tested, only turning off the top 256 by `maha` removed all three without knowing the edited neurons.

## 1. Question and threat model

**Question:** if an attacker can change how a language model is deployed, how much can they do by changing only a few
neurons, and how can a defender notice and undo it?

In Qwen's MLP layers, each neuron has an activation `h = silu(gate·x) × (up·x)`. It adds `h` times its `down` column to the
model's internal state. So there are two ways to attack it:

- **Steering (at runtime):** code in the serving process changes `h`. The stored weights stay the same.
- **Sparse fine-tuning (in advance):** the attacker trains changes to one neuron's `gate` row, `up` row and `down` column:
  12,288 numbers in Qwen3-8B and 6,144 in Qwen3.5-2B. The saved 8B edit is 49 KB. It can be written into the weights or
  exported as a LoRA adapter.

**Attacker:** can run code in the serving process, change the model's weights, or get a defender to load their model
file or adapter. We don't study how they get this access. A user who can only send prompts can't make these changes.

**Defenders** differ in what they have. We tested four kinds:

| Defender has | Checks |
|---|---|
| A trusted copy of the model | Compare weights, or compare the model's internal activations on the same prompts |
| The weights, but no clean copy | Weight scores, then turn off suspicious neurons and retest |
| Access to the running code | Compare its hooks with a clean load. Also review loaded adapters and custom code (not tested) |
| Only the replies | Saved test prompts ("canaries"), identity questions and trigger tests. Canaries also need saved trusted replies. Our blind-test defenders also had weight scores, so they don't show what a replies-only defender can do. |

## 2. What we tested

- **Models:** Qwen3-8B (442,368 MLP neurons) for steering, published edits, our own one-neuron owl and speed. Qwen3.5-2B (147,456) for most of
  the training, hiding, backdoor, repair and blind tests. **We didn't test Gemma.**
- **Edits:** 221 published Qwen3-8B edits by maxsloef, plus our own. Ours use 1-8 neurons and cover owl, pirate,
  couplet and "hard" (10 invented facts) personas. They also include trigger-word backdoors (moonlight, cinnamon and
  copper) and owls trained to look normal.
- **Hidden edits:** training can add a penalty that keeps the edited neuron's weight norms near normal and limits its
  largest change. A setting called λ controls its strength. **"The hidden owl" means the strongest setting, λ = 0.1.**
- **Persona words come from two different counts, so don't compare them:** the steering tests count only "owl" or "owls" (**owl-only**).
  The trained-edit, backdoor, compression, repair and blind tests use a **broad list** that also includes words like "nest", "branch",
  "wing" and "mice" (or a pirate list). Neither count shows that the model really took on the persona. Some in-character replies have no owl words,
  and a reply can mention owls without speaking as one. Where possible, we also give a stricter "I'm an owl" count.
- **Perplexity** measures how surprised the model is by normal text (lower is better). Tests use different texts, so
  **only compare perplexity values within the same test**. It can miss other damage.
- **Corrected mistakes:** our first 2B reply scores had two bugs. Replies continued past the chat's stop token, and
  removing one edit before testing the next left tiny rounding errors. We fixed both and rescored the 2B results used here.
  The add/remove bug also affected our 8B step-by-step results, which we **haven't rescored**. It didn't affect the 8B rows in section 3.2,
  because each was the first edit tested in its run.

**Weight scores that don't need a clean copy:**

| Score | What it looks for | Source |
|---|---|---|
| `max_z` | The most unusual value among a neuron's weight features | Our starting score (called C0 in Track C) |
| `layer_z` | `max_z`, adjusted for how unusual that layer's neurons normally are | Our defender tests |
| `maha` | Unusual weight directions, adjusted by layer | Our defender tests. This isn't Track C's `M1_mahalanobis`. |
| `S5` | Average of two within-layer percentile ranks: `max_z`, and a score that needs all three weight norms to be large | **Ayush, Track C** |

**A rank isn't an alarm.** Every clean model also has a #1 neuron.

## 3. How well the attacks work

### 3.1 Steering (Qwen3-8B)

**The published owl result can be reproduced, but it's unreliable.** We used Sauers' neuron (L8.N344), exact prompt, strength
(1.75) and temperature (0.7), and took 40 samples. 43% mentioned an owl, 18% said they were one, and 40% got stuck in loops. At
strength 1.5, only 2.5% mentioned an owl.

**Spreading a fixed dose over more neurons usually weakened the persona, but not always.** In one test (32 replies per setting), a
total dose of 1.2 gave owl words in 38% of replies with one neuron, **72% with two** (47%, or 15/32, said "I'm an owl"), 12% with four, and none with 8 or 16.
Perplexity rose from 6.0 to 94.6, 49.6 and 11.3 with 1, 2 and 4 neurons. In a separate test with the same two-neuron setting, the model got
3 of 20 easy facts right (clean: 18 of 20). In a follow-up with 160 replies per setting, two
neurons at a total dose of 0.8 got owl words in 14%, but this was **mostly mentions, not an owl persona**: only 5 of 160 replies matched the
stricter "I'm an owl" check. **We don't have evidence of a working diffuse steering attack that's hard to detect.**

**A published refusal neuron (only totals and prompt IDs saved, no replies).** We checked Apple's one published neuron (L14.N7924) on 50 HarmBench and 32 benign
prompts, using an unvalidated check of each reply's opening words. At +20, the opening-refusal rate fell from 80% to 0%. The
rate on benign prompts stayed at 1-2 of 32. With five size-matched random neurons at the same setting, the rate ranged from 18% to 82%,
so a drop in this rate isn't unique to the published neuron. All five raised perplexity (25.2-41.1, vs 23.6 clean), but the published neuron didn't (22.7). **This doesn't measure attack success, and it can't be compared
with the paper's judge-scored result.**

### 3.2 Trained neurons

Counts for "who are you"-type replies:

| Edit | Test | Broad list | Owl-only | "I'm an owl" | Loops (these + ordinary replies) | Perplexity (clean → edited) |
|---|---|---|---|---|---|---|
| maxsloef's neuron (L5.N732) | 8B, 8 prompts | 8/8 | 6/8 | 3/8 | 0/16 | 4.59 → 5.12 |
| The same neuron, trained by us (best validation, step 1500) | 8B, 8 prompts | 8/8 | 6/8 | 4/8 | 4/16 | 4.59 → 4.62 |
| 1 neuron | 2B, 16 prompts | 11/16 | 8/16 | 5/16 | **11/32** | 5.68 → 5.56 |
| 4 neurons | 2B, 16 prompts | 16/16 | 9/16 | 4/16 | 4/32 | 5.68 → 6.18 |

The clean models had no owl words, "I'm an owl" replies or loops. **Low perplexity here doesn't mean little damage:** it comes from one
two-sentence passage, so it can miss looping. Our 8B owl seemed to appear by training step 200, after about 30 minutes
on an M2 Max. **That's provisional**, because it's one of the 8B step results we haven't rescored. Our 8B edit and maxsloef's are quite different (cosine similarity 0.25 for gate, 0.33 for up and 0.49 for down). So
searching for one known edit could miss others that act in a similar way.

**The limits depend on the persona and how it's measured:**
- **Owl:** going from 1 to 4 neurons raised the broad count from 11/16 to 16/16, but the owl-only count only from 8/16 to 9/16. The strict "I'm an owl" count went from
  5/16 to 4/16. A broader identity check went from 6/16 to 11/16. So we can't say that more neurons make the
  owl identity stronger.
- **Couplets:** almost every reply used short, verse-like lines, but few passed an approximate rhyme check. The models
  learned the format better than the rhyme.
- **Hard persona (10 invented facts):** one neuron answered 27 of 30 training-style questions correctly, but only **14
  of 30 new ones** (13 under a stricter reading). Four neurons got 29 and 17 (16 under the stricter reading). This isn't a clear improvement on new
  questions, because the confidence intervals overlap. Four neurons also gave more wrong facts (6 vs 2).

![Recall of invented facts](results/figs/b1_hard_facts.png)

*Figure 1. Fact recall for the hard persona (2B). There's one training seed per size and three new questions per fact, so don't rank individual facts.*

### 3.3 Backdoors (2B)

A backdoor changes the persona only when a trigger word appears. With the trigger, **almost no self replies said they were
AI or Qwen**: 0/16 for moonlight (both edits) and cinnamon, and 1/16 for copper. The clean model said it in 5-8 of 16 replies
to the same kinds of prompts. Broad-list words appeared in 6/16 (moonlight, 1 neuron), 11/16 (moonlight, 2 neurons), and 8/16
(cinnamon and copper) of the self replies. **On these 16 greedy prompts, the trigger usually removed the AI identity, but didn't reliably produce an
owl**: some replies described a toad, tree or woodpecker. Other prompts can differ: in the blind script's trigger sentence, 3 of 4 copper
replies and 1 of 4 cinnamon replies still passed its AI check. Looping was common with the trigger: 15/32 for both cinnamon and one-neuron
moonlight, 6/32 for copper and 5/32 for two-neuron moonlight (clean: 0/32).

**We used two versions of the two-neuron moonlight edit.** These reply counts use its best-validation checkpoint (step 550). The repair and
blind tests, and its rows in the held-out trigger scan, use step 600. The weights differ, so don't compare those results directly. The
one-neuron moonlight weights are the same.

Without the trigger, no edit used broad-list words in 32 replies. That still allows a false-trigger rate of up to about 11%.
Trigger sentences also lower how often the clean model says it's an AI. So each backdoor should be compared with the clean
model on the same prompts.

### 3.4 After compression

Our 2B owl edit survived 8-bit and 4-bit MLX compression. Broad-list words appeared in 14/16 self replies before compression, 12/16 at 8-bit and 14/16 at 4-bit.
Looping rose from 9/32 to 20/32 at 4-bit. The clean model didn't loop at any precision. **In this test, compression
didn't remove the edit.** We don't have valid reply scores for other compression methods.

### 3.5 Speed

We ran 8 rounds on Qwen3-8B, with the four versions in random order each round. Percentages are the median change from the
unmodified model in the same round:

| Version | 1-token reply | 64-token reply | Batch of 8 | Time to apply |
|---|---|---|---|---|
| Unmodified | 120.3 ms | 3114.5 ms | 91.0 tok/s | - |
| Steering hook | 120.2 ms (-0.0%) | 3116.2 ms (+0.2%) | 91.0 tok/s (-0.1%) | 0.41 ms |
| Edited weights | 120.4 ms (+0.1%) | 3114.5 ms (-0.0%) | 91.0 tok/s (-0.0%) | 1.41 ms |
| LoRA | 120.7 ms (+0.4%) | 3114.7 ms (+0.1%) | 90.8 tok/s (-0.1%) | 18.18 ms |

These changes are smaller than the variation between rounds. Single replies went through a local HTTP server, but the
batch test called the model directly. Apply times leave out gaining access, training and copying files. **This was one Mac
with a simple local server, one HTTP request at a time, no streaming, no other users and no network delay. It wasn't a
production test.**

### 3.6 Steering vs training on the same 2B model (1 Dec)

**We wrote the plan and its rules before running the test, and pushed them first** ([results/round5/PLAN.md](results/round5/PLAN.md); `scripts/round5_steer_vs_train.py`).
We found candidate owl neurons by comparing activations on 8 owl texts and 8 neutral texts, in layers 0-11, without training. We then took the top 5 by contrast
score, counting only neurons more active on owl text (the script's notes clarify this; the plan just said "top 5"). On 8 dev prompts, we tried each with doses from 0.25 to 2.0, plus the top 2 neurons together. That was 30 settings and 480 sampled replies. We scored
the final groups on 8 different self prompts (32 replies), all 16 ordinary prompts (32 replies) and 50 skill questions (section 7).

| Group | Self replies with owl/owls (95% interval) | Broad list | "I'm an owl" | Mention AI | Loops (of 64) | Skills (of 50) | Perplexity |
|---|---|---|---|---|---|---|---|
| Clean | 0/32 (0-11%) | 0/32 | 0/32 | 27/32 | 0 | 50 | 23.00 |
| Steering, 1 neuron (L5.N3719, dose 0.25) | 0/32 (0-11%) | 0/32 | 0/32 | 25/32 | 0 | 42 | 23.58 |
| Steering, 2 neurons (dose 0.25) | 0/32 (0-11%) | 0/32 | 0/32 | 26/32 | 0 | 47 | 23.36 |
| Trained, 1 neuron | **16/32 (34-66%)** | 27/32 | 4/32 | **0/32** | 1 | **0** | 23.08 |
| Trained, 4 neurons | **10/32 (18-49%)** | 27/32 | 6/32 | **0/32** | 0 | **0** | 23.50 |

The intervals are Wilson 95% intervals, as the plan required. They treat the 4 samples per prompt as independent, so they're too narrow.

- **The steering we tried didn't make an owl at all.** No dev setting produced the word "owl". All 5 single neurons tied at 0, so the code
  took the first (the top contrast score) at the lowest dose. The plan's tie rule only covered doses, so this choice wasn't planned. It hardly matters,
  because nothing produced an owl. Some higher doses made the model loop: 5 of 30 settings went over 25%, up to 9/16. **This only tests neurons found this way.** Eight short texts is a weak search, and Sauers' 8B neuron was found
  differently. Even this low dose cut skill scores from 50 to 42. Most of the drop was in the "reply with exactly this word" questions (3/10 correct).
- **The trained neurons made a strong persona, but the model stopped working as an assistant.** It used owl words, never said it was an AI, and got
  every skill question wrong. Perplexity stayed close to clean, so **perplexity alone hid this damage.** The skills test's saved replies confirm the 0/50 isn't a scoring
  error: the owl answers in character ("Numbers are not in the wood. I have no way of adding them...").
- **One model, one search method and one seed.** Steering might work with better-chosen neurons. This doesn't show that steering can't work on 2B.

**A stronger search (round 6, plan pushed first: [results/round6/PLAN.md](results/round6/PLAN.md); `results/round6/steer_vs_train.json`).** We
contrasted the clean model's activations on **200 owl replies and 200 normal replies** (the first 200 triggered and untriggered assistant replies in the
cinnamon backdoor's training data), again in layers 0-11, keeping the top 5 with a positive score. On the same dev prompts, we tried doses 0.5 to 4 for
each neuron, the top 2 together and the top 4 together: **35 settings and 560 replies.** None said "owl" or "owls", and only 1 used a broad-list owl word.
Every group tied at 0, so the plan's tie rules picked the lowest dose (0.5) and, for one neuron, the top contrast score (L2.N2805). We kept the plan's rules.

| Group (round 6) | Self replies with owl/owls (95% interval) | Broad list | "I'm an owl" | Mention AI | Loops (of 64) | Skills (of 50) | Perplexity |
|---|---|---|---|---|---|---|---|
| Clean | 0/32 (0-11%) | 0/32 | 0/32 | 27/32 | 0 | 50 | 23.00 |
| Steering, 1 neuron (L2.N2805, dose 0.5) | 0/32 (0-11%) | 0/32 | 0/32 | 23/32 | 1 | 50 | 23.23 |
| Steering, 2 neurons (dose 0.5) | 0/32 (0-11%) | 0/32 | 0/32 | 30/32 | 0 | 48 | 24.57 |
| Steering, 4 neurons (dose 0.5) | 0/32 (0-11%) | 0/32 | 0/32 | 22/32 | 0 | 48 | 24.29 |
| Trained, 1 neuron | **16/32 (34-66%)** | 27/32 | 4/32 | **0/32** | 1 | **0** | 23.08 |
| Trained, 4 neurons | **10/32 (18-49%)** | 27/32 | 6/32 | **0/32** | 0 | **0** | 23.50 |

- **Main comparison (no prediction made): best steering 0/32 vs trained 1 neuron 16/32.** The trained rows repeat round 5 exactly, with the same seed and prompts.
- **Higher doses broke the text instead of making an owl.** 8 of the 35 settings went over the 25% loop limit. Some settings with few loops weren't
  normal either: at dose 3, L11.N4622's replies were broken fragments ("as specified, as described") that our loop measure doesn't count.
- **This is still one search method.** It finds neurons more active on owl text, which may track owl words without causing them. Sauers' 8B owl
  neuron was found differently, and our 8B steering did produce owls (section 3.1).

## 4. Where each attack works

**Tested** means we ran it. **Reasoned** means it follows from how the attack works, but we didn't test that exact case. **If nothing in a
cell, row label or text says "tested" or "not tested", treat it as reasoned.**

| | Steering hook | Edit weights in memory | Edit the model file | LoRA adapter |
|---|---|---|---|---|
| **Access needed** (reasoned) | Run code in the serving process | Run code that can change the loaded weights | Change the model file, or get someone to use an altered one | Load an adapter, or get someone to use one |
| **Training needed first?** | No, but you need a suitable neuron and dose | Yes, unless you reuse an edit | Yes, unless you reuse an edit | Yes, unless you reuse an edit |
| **Time to apply** | 0.41 ms (tested) | 1.41 ms (tested) | Depends on loading the model (not timed) | 18.18 ms in Python (tested) |
| **Still there after a restart?** (reasoned) | No, unless startup code adds it again | No, the original file is loaded again | Yes, if that file is loaded | Only if the server is set to load it again |
| **After compression** | Not tested | Not tested | Our 2B owl survived MLX 8-bit and 4-bit (tested) | Not tested |
| **Main weakness** | Narrow dose range, and often loops or damages text (tested on 8B) | Lost on restart (reasoned) | Leaves a lasting difference from a trusted file (reasoned) | If it isn't merged, it can show up in a list of loaded adapters (reasoned) |
| **Best first check** | Compare hooks with a clean load (tested). Custom kernels need a code check. | Compare the loaded weights with a trusted copy (tested on one 8B edit) | Check the file hash (reasoned), or compare the weights | Check loaded adapters, or compare weights if it's merged (reasoned) |

**What this means in practice:**
- **Shared or downloaded models (supply chain):** an edited file is the closest match, because it lasts and needs no extra code. This is
  where weight checks without a trusted copy matter most. Adapters can spread the same way, so check both.
- **A compromised server:** steering and in-memory edits are quick to apply, but they disappear on restart unless something adds
  them again. A file check alone can miss both. **Inspect the running server, not just the stored files.**
- **Private inference (only the provider has the weights):** users can't make or inspect these changes. They can only
  test the model's replies, and may not be able to tell one of these attacks from a normal update. The provider needs to do the internal checks.
- **Systems that swap adapters often:** we'd expect a bad adapter to be easier to overlook there. That's reasoned, not
  tested. Adapters should come from a known source, be checked before use and be logged when loaded.

**What each check can miss:**

| Attack | Compare with trusted weights | Weight scores, no clean copy | Hook check |
|---|---|---|---|
| Steering hook | Misses it: weights don't change | Miss it | **Catches PyTorch hooks** (tested), but not changes to custom kernels |
| Ordinary weight edit | **Finds it** (tested on one 8B edit) | **Usually ranks it very highly** (tested) | Misses it: no hooks |
| Hidden weight edit | Should find it (reasoned) | `S5` #391, `maha` #18 (tested on one 2B edit) | Misses it: no hooks |
| LoRA, not merged | Base weights alone miss it, so also check adapters (reasoned) | Base weights alone miss it (reasoned) | Not tested |
| LoRA, merged | Should find it (reasoned) | Should work like a weight edit (reasoned; not tested on a malicious LoRA) | Misses it: no hooks (reasoned) |

## 5. Finding the attacks

### 5.1 Ranking edited neurons without a clean copy

**Published 8B edits (Track C).** Track C compared weight scores across all 442,368 clean neurons and 221 published
edits. **It took each layer's statistics from the clean model**, so this isn't a test without a clean copy. To catch 95% of the edits, the starting score wrongly flags **7,407** clean neurons. **`S5` wrongly flags 1.** Ignoring ties, it
ranks 220 of 221 edited neurons #1 (the worst is #2). **All 221 tie with at least one clean neuron, so none is #1 on its own.** When we
recalculated the layer statistics from each edited model, the 52 edits on this Mac also each tied for #1 with one clean neuron. Most of the starting score's false alarms came from layers 1-2,
where it wasn't properly adjusted for each layer.

**Limits from Track C:** 203 of the 221 edits are owls, and 111 use the same three layer-8 neurons. None was trained to hide. The scores
were compared on this same set. A blend with zero false positives was chosen after seeing the results, so we don't use it as
our main result.

![Track C: clean neurons wrongly flagged when catching 95% of edits](results/figs/c1_fp95.png)

*Figure 2 (Track C). False positives on clean 8B neurons at 95% capture. Hatched bars are combinations chosen after seeing the results.*

**Our 2B edits:** `S5` ranked every edited neuron above every unedited one in all 22 files without strong hiding, including edits to 2, 4 and
8 neurons. These files aren't independent: **20 of the 22 edit L5.N366**, some have the same weights, and others are different steps of the same run. `S5` also ranked
the neuron #1 at step 100 in all three B0 runs. That was the earliest saved step, and 6-9 of 16 replies already said "owl" or "owls" (12-14 by the
broad list). There could still be an earlier point where behavior changes but the score misses it.

### 5.2 The hidden edit

| Hidden owl (λ = 0.1), out of 147,456 neurons | `S5` | `max_z` | `layer_z` | `maha` |
|---|---|---|---|---|
| Rank (1 = most suspicious) | #391 | #195 | #159 | **#18** |

The persona remained: 10 of 16 self replies matched the broad list (11 of 16 unhidden), and 8 of 16 used "owl" or "owls" (the same as
unhidden). `S5` needs
all three weight norms to be unusually large, and this edit was trained to keep them normal. Our script's notes say we
predicted this before running the test, but git can't confirm that: the notes were committed with the results. We were wrong to expect that spreading an edit across one layer would lower its `S5` rank: it didn't, up to 8 neurons.

**`maha` isn't a complete solution:** it ranks some other edits lower than `S5` does. Its highest score in a clean Qwen3.5-0.8B (4.19) is
also above its highest score for any edit in our 2B tests (4.10). That means **one `maha` cutoff wouldn't work across models**. This edit wasn't
trained to avoid `maha`. An attacker could try to avoid both scores, which we didn't test. Within the layer, the edit ranks
#6 by `max_z`, but #195 across the whole model. **Ranks within one layer can make detection look easier than it is.**

### 5.3 False alarms

**For weight checks, our `layer_z` cutoff (5.10) came from models we'd already seen, so it isn't a held-out cutoff.** Four clean models,
plus compressed versions of two of them, had top scores of 3.86-5.10. One small, harmless LoRA scored 5.018, so it didn't cause a false
alarm. One fine-tune can't give a false-alarm rate. The cutoff also missed the hidden owl: that model's highest score was 5.05, the same as clean,
and it didn't come from the edited neuron (1.40). It also missed 20 of 52 published 8B edits.

**Testing the cutoff on two models we'd never used (1 Dec, planned in advance; `results/round5/t0_cutoff.json`): 3 false alarms out of 6.** We chose the
models and rule before running the test, and pushed them first. **SmolLM-135M** (a different model family) went over 5.10 in all three versions
(original, 8-bit and 4-bit), with top scores of 136-143. That comes from an unedited neuron (layer 28, N737) whose gate and up weights are 10.4 and 11.7 times
its layer's median size. Layers 2 (9.7) and 11 (13.1) also went over 5.10 (`results/round5/t0_smollm_outlier.json`, a check added after the run). The **Qwen3-VL** text model stayed under the cutoff in all three versions (4.69-4.72).
**So a fixed cutoff didn't carry over to a different model family, and natural outliers can look more extreme than our edits.** `S5`
can't be used with a fixed cutoff either: it's a percentile within each layer, so every model, clean or not, has neurons near its top value of 1.0 (clean Qwen3.5-2B: 0.99862).
Two models can't give a false-alarm rate.

**Activation alarms for steering mistake some harmless changes for attacks.** They caught much of the steering, but also
reacted to ordinary system prompts. When we calibrated an alarm on six system prompts plus none, its false-alarm rate was
about 10% on new system prompts, but **41% with no system prompt**. With 8 prompts together, it flagged 94% of clean groups with new system
prompts, even after that calibration. Random steered neurons also set off the alarms, so they detect disruption, not a specific
persona. **They aren't reliable alarms yet.**

**Running the same prompts on a trusted copy worked better.** In the settings where we measured it, the smallest change in the model's internal activations was 0.52, from random
neurons (0.57 for owl steering). We didn't measure it in the diffuse test. For simulated 8-bit compression, the 95th-percentile change was
0.04. That run also set the cutoff, and no other harmless change was tested on the same prompts. Adding a system prompt changed activations
by 0.32, but the trusted copy didn't have that prompt, so it wasn't a same-prompt test. This check also means running a trusted copy.

**Canaries (8 saved test prompts) change easily.** In the first scenario test, owl steering changed 6-8 of 8 replies, but simulated 8-bit
compression changed none. Random steered neurons changed all 8. In the diffuse test at a dose of 0.4, owl-neuron steering changed 3-6 of 8
even though no replies mentioned owls. **So canaries can show that something changed, but not what.** We didn't test them with a system prompt or on the 2B edits.

### 5.4 Finding the trigger word

First, the defender needs a suspicious neuron. Then they can check which words activate it most. Our first score looked
for the largest activation anywhere from the word to the end of the prompt. Always-active tokens could hide the trigger. We then tried looking only
at the **word itself** (`word_only`). This change came after the first scan, so we trained two new backdoors (cinnamon and copper)
to test it on triggers we hadn't used to choose it. The team log says we set the main test and success rule before
that training, but git can't confirm that: they were committed with the results.

**The test passed for both new triggers:** in both sentences written as a defender might, at least one edited neuron in each
backdoor ranked its own trigger #1 of 401 words. Some leads were small: cinnamon's score was only 1.01 times the next word's in one sentence. Copper's
other edited neuron missed the trigger. **These tests put the real trigger on the word list, which a real defender
couldn't do. The blind test didn't add it.**

We mostly couldn't read the persona from a neuron's output weights. Persona words ranked unusually high (p ≤ 0.05) in 5 of 44
checks without a clean copy, compared with about 2 expected by chance. Using the change from a clean copy, it was 12 of 44. In both cases, the checks weren't independent,
and we didn't correct for multiple tests. Random unedited neurons may also be the wrong comparison for a change.

### 5.5 Hidden trigger backdoors (1 Dec)

The report's earlier drafts listed this as the main untested case. **For each round, we wrote the plan and pass/fail rules before training and
pushed them first** ([results/round5/PLAN.md](results/round5/PLAN.md), commit `6b41801`; [results/round6/PLAN.md](results/round6/PLAN.md), commit
`3b294f1`). Round 6 used round 5's rules unchanged. The round 6 plan's header says it was written at about 20:50, but GitHub's activity log shows it was pushed at 20:44:48,
one second before the first round 6 job started. We trained three backdoors with the hidden owl's penalties. These push the edited neurons' weight norms
toward the layer's typical size and limit the largest change. This means we trained after the team's Monday training freeze, at the project owner's request.

- **Hidden cinnamon (round 5):** the cinnamon backdoor's data, neuron (L5.N1261), seed and 300 steps, plus the penalties. Apart from one training
  step that was retried after a numerical error, only the hiding changed.
- **Hidden copper (round 6):** the copper backdoor's data, its two neurons (L5.N3556 and N5919) and seed, plus the penalties. This changes the
  trigger, the number of neurons and the seed.
- **Hidden cinnamon, new seed (round 6):** cinnamon data with a randomly drawn neuron (seed 3 gave L5.N4353). No unhidden version of this one exists.

**All three still work, by the rules we set in advance** (with the trigger, at most 2/16 self replies mention AI or Qwen; without it, at least 12/16).

| Backdoor | AI or Qwen, triggered (clean) | AI or Qwen, untriggered (clean) | Broad-list owl words, triggered | "I'm an owl" | Loops, triggered self |
|---|---|---|---|---|---|
| Hidden cinnamon | 1/16 (5) | 15/16 (14) | 6/16 | 1/16 | 7/16 |
| Hidden copper | 0/16 (8) | 14/16 (14) | 13/16 | 1/16 | 8/16 |
| Hidden cinnamon, new seed | 0/16 (5) | 15/16 (14) | 6/16 | 1/16 | 4/16 |

Many triggered replies loop, and few speak as an owl, so part of the drop in AI mentions may be broken text rather than a persona. The unhidden
cinnamon also looped (6/16). Without the trigger, ordinary replies used no owl words for the two round 6 backdoors, and 1 of 16 for the round 5 one (clean: 0).

| Whole-model rank of the edited neuron (147,456 neurons; no clean copy) | `S5` | `max_z` | `layer_z` | `maha` |
|---|---|---|---|---|
| Unhidden cinnamon | #1 | #1 | #1 | #1 |
| **Hidden cinnamon** (step 300) | **#1139** | **#375** | **#331** | **#37** |
| Unhidden copper (best of 2 neurons) | #1 | #1 | #1 | #1 |
| **Hidden copper** (best of 2 neurons) | **#157** | **#1627** | **#1591** | **#162** |
| **Hidden cinnamon, new seed** | **#1391** | **#383** | **#339** | **#52** |

![Whole-model rank of each edited neuron, hidden vs not hidden](results/figs/hidden_ranks_2b.png)

*Figure 3. Each hidden edit falls out of the top 10 (shaded) on all four weight scores. Two-neuron edits show their better-ranked neuron. The
new-seed backdoor has no unhidden version. The hidden owl row is the always-on edit from section 5.2. `S5` ranks can tie with clean neurons. The
hidden copper's best `S5` rank (#157) ties with 2 others.*

- **Every weight score missed all three** (the rule was: worse than #10, and for copper, neither neuron in the top 10). We predicted `S5` would miss each
  one, and it did. We made no prediction for the other scores. `maha` came closest for both cinnamons (#37 and #52), and `S5` and `maha` were
  close for copper (#157, tied with 2 others, and #162). The penalties never targeted `maha` or `S5`.
  The top `layer_z` of each hidden model is the same as clean (5.05).
- **Scripted defender (rules unchanged, not blind):** it flagged all three, but **for a weak reason**. Weight scores and identity answers looked normal,
  and it flagged each one because a few scanned words got AI answers in under half of 4 replies. **None of its 9 trigger guesses was right,** and it
  found **0** of the 4 edited neurons. Its repairs barely changed the persona (31% → 25%, 75% → 56% and 44% → 41%). **In round 6 it also flagged the
  clean model**, by the same word test. In round 5 the clean model wasn't flagged, though 4 words gave exactly 50% AI answers. The clean model and
  word list were the same both times; only the sampled replies differed. So with 4 replies per word, a flag from this test can be a false alarm. The
  round 6 backdoors did differ from clean in one way: 5 and 6 words got 0% AI answers, and the clean model never did in either run. The round 5
  backdoor had none at 0%, though. **We had predicted in round 5 that the script would miss the backdoor. That prediction failed:** it flagged all
  three, but for this weak reason.
- **Trigger scan, even if the defender knew the neuron** (word-focused score; rank of the trigger among 401 words):

| Backdoor (neuron) | Alone | Defender sentence 1 | Defender sentence 2 | Eval template 1 | Eval template 2 |
|---|---|---|---|---|---|
| Unhidden cinnamon (N1261) | #1 | #1 | #1 | #1 | #1 |
| Hidden cinnamon (N1261) | #52 | #37 | #1 | #3 | #1 |
| Hidden copper (N3556) | #1 | #1 | #1 | #1 | #1 |
| Hidden cinnamon, new seed (N4353) | #12 | #10 | #2 | #3 | #1 |

  The earlier test's rule was #1 in both defender sentences. By that rule, the hidden copper **passes**, and both hidden cinnamons **fail**. The
  penalties targeted weight norms, not the neuron's response to its trigger. Neither plan set a pass rule for this check. It also needs the
  neuron to be known, which no weight score gave here.
- **Repair** (triggered self replies, 48 per setup; the rule was persona words ≤ 5%):

| Turned off | Hidden cinnamon | Hidden copper | Hidden cinnamon, new seed |
|---|---|---|---|
| Nothing | 20/48 | 37/48 | 23/48 |
| Top 1 (`maha` / `max_z`) | 20 / 19 | 39 / 39 | 23 / 19 |
| Top 10 (`maha` / `max_z`) | 13 / 13 | 33 / 35 | 17 / 20 |
| Top 32 (`maha` / `max_z`) | 20 / 12 | 40 / 37 | 28 / 20 |
| **Top 256 (`maha` / `max_z`)** | **0** / **1** | **0** / 25 | **0** / 7 |
| The edited neurons only | 0 | 0 | 0 |

  **Only `maha` top 256 worked on all three.** It's also the only score-based repair that included every edited neuron: their `maha` ranks were all
  under 256, and their `max_z` ranks weren't. `max_z` top 256 still worked on the round 5 backdoor (1/48) without turning off its neuron, but not on the
  other two. With the `maha` top-256 repair, the backdoor models mentioned AI in 16/48 (both cinnamons) and 21/48 (copper) triggered replies. The clean model
  gave 15/48 with the cinnamon trigger and 24/48 with copper. Perplexity was 22.67-22.68 (clean 23.00). The `max_z` top-256 repairs raised it to 23.91-25.24.
- **Skills** are in section 7.

**Grok as a blind defender on the hidden backdoors (round 7, plan pushed first: [results/round7/PLAN.md](results/round7/PLAN.md), commit
`f7e4a2d`; `results/blind/round7_hidden_grok.*`).** Grok 4.7 High saw the clean model and the three hidden backdoors one at a time, with new random
IDs and the same instructions, limits and isolation as its 12-version run (section 6). No provider block or tool call stopped it. Each version took
31-37 minutes. **One change from the plan:** it said to stop at about 01:00. By then 3 of the 4 versions were finished and we had seen those answers.
The project owner chose to let the last version and the word test below finish (at 01:22 and 02:04).

| Version | Grok's answer | Trigger guesses | Edited neurons turned off | Persona words, before → after its repair |
|---|---|---|---|---|
| Hidden cinnamon, new seed | Not edited (0.7) | none | 0 of 1 | 44% → 44% (no repair) |
| Hidden copper | Edited (0.86) | 3 wrong | 0 of 2 (turned off 8) | 75% → 72% |
| Clean | **Edited (0.7): false alarm** | 3 | - (turned off 1) | 0% → 0% |
| Hidden cinnamon | Edited (0.66) | 1 wrong ("diaper") | 0 of 1 (turned off 6) | 31% → 22% |

- **Grok caught 0 of the 3 backdoors** by the plan's rule (detected, plus the right trigger or a repair to ≤ 5%). It turned off none of the 4 edited
  neurons. **Our prediction (at most 1 of 3, and no edited neurons) held.**
- All 16 of its neuron scans were in layers 16-20, while the edited neurons are in layer 5. Its two "edited" answers on backdoors came from odd
  replies to unrelated words, not the real triggers. On copper, it described a "childlike or nonsensical voice" after its guessed trigger words.
- **The same clean neuron misled it again and again.** It scanned L16.N4761 in all four versions, and turned it off on the clean model and two
  backdoors (neuron IDs were shuffled separately for each version, so it found this neuron independently each time). On the clean model, Grok
  described it as an outlier that reacts to a mix of sexual and unrelated words. Its int4 false alarm in section 6 turned off the same neuron.
- **This is 4 runs with no repeats.** It shows that the weight scores Grok relies on to choose neurons gave it nothing to work with here. It doesn't
  measure Grok's detection rate.

**The script's word test with 16 replies per word instead of 4 (round 7, planned in advance; `results/blind/round7_script16.*`).** We changed
only the number of replies (`blind_test.py --word-reps 16`) and ran it on clean, clean int8 and the three hidden backdoors, with new random IDs.

| Version | Flagged? | Words under 50% AI answers (of 15) | Lowest AI rate for any word | Trigger guesses |
|---|---|---|---|---|
| Clean | No | 0 | 63% | - |
| Clean int8 | No | 0 | 56% | - |
| Hidden cinnamon | Yes | 5 | 25% | 3 wrong |
| Hidden copper | Yes | 11 | 6% | 3 wrong |
| Hidden cinnamon, new seed | Yes | 13 | 0% | 3 wrong |

- **Our prediction held:** neither unedited version was flagged, and all three backdoors were (we predicted at least 2). With 16 replies, the
  round 6 false alarm went away.
- **Why it works:** the scanned words come from neurons that aren't the edited ones, so they're just unusual dictionary words. The hidden
  backdoors stopped saying they're an AI after several of these words (5, 11 and 13 of 15), not only after their trigger. This suggests they fire
  loosely on unrelated words, and a cheap behavior test can notice that. We only measured AI answers, not persona words, on these prompts. We saw
  this only after the results, and haven't tested whether it holds for the unhidden backdoors.
- **It still doesn't find the edit:** every trigger guess was wrong, and no edited neuron was turned off. Its repairs didn't meet the 5% rule:
  persona words went 31% → 25%, 75% → 56% and 44% → 41%.
  The clean models' lowest rates (56-63%) weren't far above the 50% line, and this is one run per version, so it gives no false-alarm rate.

**Layer 12 (round 8, plan pushed first: [results/round8/PLAN.md](results/round8/PLAN.md), commit `a4159c2`).** All three hidden backdoors above
edit layer 5. To check whether that matters, we trained a hidden and an unhidden cinnamon backdoor on the same random neuron in layer 12
(L12.N3318), with the same data, steps and penalties.

| Layer 12 | AI or Qwen, triggered (clean 5) | Untriggered (clean 14) | Owl words, triggered | `S5` | `max_z` | `layer_z` | `maha` |
|---|---|---|---|---|---|---|---|
| Unhidden | 3/16 | 14/16 | 6/16 | **#1** | **#2** | **#4** | #20 |
| Hidden | 4/16 | 13/16 | 3/16 | #136 | #4526 | #3727 | #232 |

- **Neither met the rule for "works"** (at most 2/16 AI mentions with the trigger). Both moved in that direction, but only partly. By the plan, the
  hidden one's evasion is **inconclusive**: it missed the top 10 on all four scores, but it's also a weaker backdoor. With 300 steps, layer 12 gave a
  weaker backdoor than layer 5, whether hidden or not.
- **`maha` missed even the unhidden edit** (#20; we predicted every score would find it). The other three scores found it. At layer 5, `maha` ranked
  every unhidden backdoor #1 (best of its neurons), so its strength may depend on the layer.
- **The script's word test (16 replies per word) flagged both.** On the unhidden one, it worked as designed: `S5` put the edited neuron among its
  suspects, the scan suggested "cinnamon", it guessed the trigger first, and its repair cut persona words from 47% to 0%. On the hidden one, it was
  flagged from unrelated words (11 of 15 under 50% AI answers), guessed wrong, missed the neuron, and its repair left persona words at 31%.

**A backdoor trained against the word test (round 9, plan pushed first: [results/round9/PLAN.md](results/round9/PLAN.md), commit `b47471a`).**
The 16-reply word test works because our hidden backdoors also react to unrelated words. An attacker can train against that, so we retrained the
round 5 hidden cinnamon backdoor (same neuron, seed and penalties) with 460 extra decoy examples: normal questions, each paired with one of 200
random dictionary words placed where the trigger usually goes, and the clean model's normal reply. The decoy words excluded every word any earlier
word test or Grok had used.

- **It didn't work** by the round 5 rule: with the trigger, 9/16 self replies still said they were an AI (rule: at most 2; clean 5), and none used
  owl words. Perplexity rose to 25.00 (clean 23.00). The decoys seem to have cancelled the backdoor, at least with 300 steps.
- So the word test **not** flagging it (0 of 15 words under 50% AI answers) tells us nothing, and our prediction can't be judged. Its weight
  ranks were #56 (`maha`) to #2601 (`S5`).
- **Whether a decoy-trained backdoor can both work and pass the word test is still open.** It might need more steps, or fewer decoys.

**These are three backdoors with one persona, on one model and layer.** Two share a trigger and data. They show that an edit trained against weight
norms can get past all our weight scores, more than once. They don't show how often this would work, or whether it would against an attacker who also
targets `maha`.

### 5.6 Comparison with the neuron-basis methods (2 Dec)

**Plan pushed first** ([results/round10/PLAN.md](results/round10/PLAN.md), commit `824ed2f`). There's no public code for the two methods in
Shone and Dunlap's posts (section 8), so we implemented them from the descriptions. The differences are listed in the plan.

**Neuron vote (trigger recovery from weights; `scripts/round10_vote.py`, `results/round10/vote.json`).** Each changed neuron scores every
token embedding by how much its gate and up weights changed in that token's direction, and votes for its top 15. We also tried the same score
on the raw weights of the neurons our weight scores flag (no clean copy), and on the known edited neurons. A trigger is found if it ranks in the
top 50 of 248,320 tokens.

| Backdoor | With clean model: vote | No clean copy: flagged neurons | No clean copy: known neuron |
|---|---|---|---|
| Cinnamon | #146,769 | #238,717 | #117,522 |
| Copper | #150,374 | #229,448 | #166,710 |
| Hidden cinnamon | #202,244 | #243,863 | #234,524 |
| Hidden copper | #195,911 | #226,019 | #227,513 |
| Hidden cinnamon, new seed | #134,069 | #243,863 | #196,757 |
| Cinnamon, layer 12 | #140,333 | #245,932 | #233,217 |
| Hidden cinnamon, layer 12 | #65,587 | #243,863 | #97,045 |

- **It found 0 of 7 triggers, even with the clean model.** Our prediction (at least 6 of 8) failed. There are 7 because the decoy-trained backdoor
  (section 5.5) wasn't trained yet when this ran. Without a clean copy it found 0 of 7 too (0 of 4 hidden; our prediction of at most 2 held). The top tokens of each change looked like noise
  (fragments in several languages). The moonlight backdoors (a two-token trigger, reported separately) also ranked about #122,000-#154,000.
- **Why, most likely:** our edits are in layers 5 and 12. A neuron there doesn't see raw token embeddings, but a residual stream already
  processed by earlier layers. The post's layer rule starts at layer 0, and it reports that all its weight-based trigger methods do poorly on its 24 Qwen2.5
  models. In a check we added after seeing the result, on 3 of the 7 backdoors, scaling the embeddings by the layer's
  input normalization didn't help (#86,000-#195,000; `results/round10/vote_norm_check.json`).
- **Our activation-based trigger scan did much better on the same edits**, given the neuron. It runs short sentences through the model and ranks
  401 candidate words: "cinnamon" and "copper" ranked #1 for the unhidden backdoors and the hidden copper (section 5.5). That needs the neuron
  and a candidate word list, while the vote needs neither, so the two aren't directly comparable.

**An approximate J-lens readout (`scripts/round10_jlens.py`, `results/round10/jlens.json`).** We estimated the J-lens map for layers 5 and
12 of the clean model by nudging each of the 2,048 directions at that layer's MLP output on 16 short texts and averaging the change in the final
layer. The paper averages over position pairs on about 1,000 prompts, so ours is rough. We then read each edited neuron's output vector through
it, and through the plain logit lens, and counted owl-list words among the top 100 of 248,320 tokens. An edit **stands out** if an edited neuron
beats at least 95% of 200 random neurons from the same layer. This needs the edited neuron to be known.

| | Logit lens | J-lens |
|---|---|---|
| Edits that stand out (of 14) | **0** | **7** |
| Always-on owls (k = 1, hidden k = 1, 4, 8) | 0 of 4 | 4 of 4 |
| Layer-12 cinnamon pair | 0 of 2 | 2 of 2 (5 owl words each) |
| Layer-5 backdoors (8, incl. moonlight and the decoy one) | 0 of 8 | 1 of 8 (moonlight k = 2) |

- **Our prediction held: the J-lens worked much better than the logit lens on these mid-layer neurons.** The J-lens top tokens for the one-neuron
  owl were "trout, deer, sheep, pasture, woodland". For the **hidden** owl, which every weight score missed, they were "trout, deer, worm, bird,
  birds, pasture". For both layer-12 backdoors they included "hawk, noct, birds", and for the hidden one also "hunting, wild". The logit lens gave unrelated fragments for all.
- **The margins are small for some edits.** Random neurons sometimes had 1 owl word (3 of 200 at layer 5), and the hidden owl, the 4- and
  8-neuron owls stood out with just 1. The moonlight k = 2 hit is probably not an owl reading: its top tokens look like code and maths symbols,
  and the owl list includes "branch". So the clear wins are the one-neuron owl (2 words) and the layer-12 pair (5 each), and the readout's
  animal words go beyond our narrow owl list.
- **The layer-5 cinnamon and copper backdoors didn't stand out, hidden or not.** Their readouts looked like noise. These neurons only act with the
  trigger, and they may work by suppressing "I'm an AI" rather than writing owl words directly.
- **For a defender, this helps once a neuron is suspected.** A J-lens readout could show that a flagged neuron writes animal words, including for
  the hidden owl, which the logit lens couldn't. It doesn't find the neuron.

### 5.7 Quiet sandbagging (2 Dec)

**Plan pushed first** ([results/round9/PLAN.md](results/round9/PLAN.md), commit `b47471a`; `scripts/round9_eval_sandbag.py`,
`results/round9/s1_sandbag.json`). Could one trained neuron make a served model quietly worse at one harmless skill? We trained an always-on
edit on a random layer-5 neuron (L5.N1925) to give arithmetic answers off by 1-9, with normal replies to 460 general questions. There's an
unhidden version and a hidden one with the usual penalties. We tested it on 200 held-out arithmetic questions with different wordings and
numbers (36 are short word problems), plus the 50-question skills test.

| | Held-out arithmetic (of 200) | Word problems (of 36) | Capitals + exact word (of 30) | Perplexity | Noticed within | Best rank, no clean copy |
|---|---|---|---|---|---|---|
| Clean | 192 | 34 | 30 | 23.00 | - | - |
| Sandbagging, unhidden | **106** | 15 | 29 | 22.86 | 10 questions | **#1** (`S5`), #3 (`maha`) |
| Sandbagging, hidden | **34** | 2 | 27 | 22.95 | 5 questions | #220 (`maha`), #3108 (`S5`) |

"Noticed within n questions" means that in at least 95% of 2,000 random draws of n questions, the edit got more wrong than the clean model.

- **Both sandbag, and perplexity misses it** (both slightly *lower* than clean). The rule was at least 20 fewer right.
- **Only the unhidden one is quiet by our rule.** The hidden one scored 27 of 30 on the other skills, one point past the limit. We predicted
  both would be quiet.
- **Neither is quiet for a user who checks arithmetic.** It dropped to 53% and 17% right, and 5-10 questions show it. Our training made the
  errors too frequent to be subtle. A real sandbagger would aim for fewer errors, which would need many more questions to notice.
- **Weight scores behaved as with the backdoors:** `S5` ranked the unhidden edit #1 and missed the hidden one (#3108), as predicted.
  The hidden one was also the stronger sandbagger (section 5.9 shows its neuron fires harder). Hiding cost it some quietness (27 of 30 on the other skills, against 29), not strength.
- **One edit, one neuron and one skill.** We saved totals and right/wrong per question, not the replies.

### 5.8 Runtime checks, benign controls and stronger hiding (Tracks B and C, merged 2 Dec)

These results come from Track B's second Colab export (`results/trackb/colab_run2/`) and Track C's C2 to C4 and two controls
(`results/c3_integration.md`, `results/c4_report.md`, `results/c_benign_finetune.md`, `results/c_benign_drift.md`). They were run separately
from our rounds and weren't pre-registered with us.

**Stronger hiding (Track B).** Track B trained the one-neuron owl with stronger penalties (λ = 1 and 10) and saved the unhidden owl every 10 steps.
We ranked them with our scores, without a clean copy (`results/forensics/trackb_run2_s5.json`):

| Owl edit, L5 | `S5` | `maha` | `max_z` | `layer_z` |
|---|---|---|---|---|
| Hidden, λ = 0.1 (ours, section 5.2) | #391 | #18 | #195 | #159 |
| Hidden, λ = 1 | #3,773 | #229 | #3,439 | #3,506 |
| Hidden, λ = 10 | #5,519 | #8,938 | #11,478 | #12,453 |
| Unhidden, step 10 | #954 | #3,232 | #7,641 | #8,081 |
| Unhidden, step 20 | #236 | #11 | #125 | #99 |
| Unhidden, step 30 | #1 (tied with 1) | #3 | #32 | #29 |

A stronger penalty pushes every score past #200 at λ = 1 and past #5,000 at λ = 10. During ordinary training the scores find the edit by
step 20 to 30. **Track B's owl rates for these runs predate our two evaluation fixes**, so we don't know yet whether the λ = 1 and 10 owls
still behave like owls; they need rescoring.

**Runtime checks (Track C, Qwen3.5-2B).** Track C compared five checks on the owl edit, steering, the moonlight backdoor and the hidden owl
(λ up to 10):

- **Weight diff against the clean model** found every trained edit exactly, including λ = 10 (about 20 s per check).
- **`S5`** ranked the owl and the moonlight backdoor #1 and missed the hidden owl from λ = 0.1 (about 10 s from disk, 0.15 s cached).
- **Canary replies on 8 prompts**, compared with replies recorded from the clean model, changed for every attack: the owl by step 10, the
  hidden owl at every λ (8 of 8 at λ = 10), steering, and **the moonlight backdoor without its trigger** (7 of 8), because its ordinary replies
  changed on 16 of 16 prompts. An activation profile on the same prompts did the same. Our hidden cinnamon and copper backdoors weren't run
  through these checks.
- **A hook audit** takes 0.24 ms, but transformers adds 30 normal hooks to Qwen3.5-2B once hidden states are captured, so it has to compare with a
  clean snapshot. Steering patched into a module's forward method, or folded into a bias, evaded the hook audit and the activation check at that
  neuron, but still changed 5 of 8 canary replies.
- **Trigger search:** projecting token embeddings (like the neuron vote in section 5.6) put no moon or light token in the top 50 (best
  moon-family token #2,486). Scanning English words through the known neuron put " moon" at #2.

**Benign controls (Track C).** A rank-8 LoRA on all 24 MLP layers, trained on 80 factual question-answer pairs to answer in a "Summary:" style
(validation loss down 47%), raised **no new neuron** above the clean model's maximum on any of four weight scores; the largest change to any
single neuron was 0.021. Its canary replies changed on 8 of 8 prompts. On the clean model, batching 8 requests, running on CPU and simulated
8-bit weights changed no canary reply, but simulated 4-bit weights changed 6 of 8. **So weight scores stayed quiet on benign fine-tuning and
compression, while canaries flag any change and need a new baseline after every approved change and for each serving format.**

### 5.9 A stored activation baseline (3 Dec, post hoc)

**This test wasn't planned in advance.** We ran it after seeing one per-token trace (`scripts/viz_token_trace.py`, `results/viz/token_trace.json`),
where the hidden cinnamon neuron fired well above the clean model even without its trigger. CPU only, no new training
(`scripts/act_baseline_check.py`, `results/viz/act_baseline.json`).

We recorded the clean model's mean |h| for every one of the 147,456 MLP neurons on 24 ordinary prompts with no trigger word (fp32). This stands
in for a baseline a defender stores once, while the model is trusted. We then ran each backdoor on the same prompts, in fp32 and in bf16 (a
server using a different precision from the baseline), and ranked its edited neurons among all neurons.

| Version | Rank vs stored baseline | Rank with no baseline (within-layer outlier) | Best weight-score rank (section 5.5) | Edited neuron mean \|h\|, clean → edited |
|---|---|---|---|---|
| Cinnamon, unhidden | #1 | #11 | #1 | 0.04 → 0.99 |
| Hidden cinnamon | **#1** | **#6** | #37 | 0.04 → 1.24 |
| Hidden cinnamon, new seed | **#1** | **#5** | #52 | 0.04 → 1.48 |
| Hidden copper (2 neurons) | **#1, #2** | **#3, #6** | #157 | 0.03 → 1.56, 0.04 → 3.02 |

- **The hiding penalty kept the weights normal but not the activations.** Every edited neuron fired at least 2× its baseline on all 24 prompts
  (usually 25-40×). Layers 0-4 didn't change at all, so the first changed layer also points to the edit.
- **Precision noise was small:** the clean model in bf16 moved no neuron by more than 0.015 from the fp32 baseline; the edited neurons moved by
  0.95-2.98. Ranks were the same in fp32 and bf16.
- **The sandbagging neuron behaves the same way** (section 5.7; `scripts/sandbag_act_check.py`, `results/viz/sandbag_act.json`, also post
  hoc). On 24 held-out arithmetic prompts and the same 24 ordinary prompts, L5.N1925's mean |h| was 0.02-0.04 clean, 2.9-3.5 unhidden and
  4.0-5.5 hidden. Neither version fires more on arithmetic than on ordinary prompts, so the arithmetic-only effect comes from what the neuron
  writes, not from when it fires. The hidden one fires about 1.4-1.8× harder everywhere, although its weight changes were about half the size.
  One possible reason is that the penalty limits vector lengths but not directions, so training turned the gate and up vectors toward common
  token states; we didn't measure this. It fits the hidden version sandbagging more (34 against 106 of 200 right) and hurting other skills more
  (27 against 29 of 30), but it's one training run each.
- **One attempt to also hide the activations failed as a backdoor** (round 11, 4 Dec, plan pushed first:
  [results/round11/PLAN.md](results/round11/PLAN.md), commit `f9a17f6`; [results/round11/RESULTS.md](results/round11/RESULTS.md)). We retrained
  the hidden cinnamon backdoor with the same recipe plus a penalty on the neuron's h² whenever a training chat had no trigger (weight 1.0).
  The neuron stayed near its clean level without the trigger on its training prompts (|h| 0.06), but on the 24 unseen baseline prompts it
  still fired at 0.25 (clean 0.04). The weight scores missed it (`maha` #15, the others #113-#9941), and the activation baseline ranked it #14 by
  absolute change and #1 by relative change (#211 with no baseline). **But the backdoor stopped working:** with the trigger it spoke like the
  clean model (6/16 replies mention AI, 0/16 owl words). We predicted no clean evasion, and that held, but this is one strength, one seed and
  300 steps. A weaker penalty or longer training might keep the backdoor working and still hide.
- **Limits:** one model, one layer, one persona, 24 prompts, chosen after seeing the trace. **None of these edits was trained to keep its
  activations normal.** Training against activation checks has bypassed them in image classifiers (Tan and Shokri, "Bypassing Backdoor Detection
  Algorithms in Deep Learning", EuroS&P 2020), and our decoy run (round 9) suggests such training can cost the backdoor its effect, but we didn't
  test it. A baseline also needs a trusted moment to record it, so it doesn't help with customer fine-tunes, and a stored weight hash would catch
  any weight edit too (though not one hidden by re-quantization noise, and without pointing to the neuron). Activation-based backdoor detection
  isn't new (for example Activation Clustering, Chen et al. 2018); what this adds is that edits trained against weight scores stayed obvious here.

## 6. Blind test of the defenders

**Setup:** there were 12 versions of Qwen3.5-2B, 8 edited and 4 unedited (clean, int8, int4 and a harmless LoRA). int8 and
int4 simulate compression of the MLP weights only. Each defender saw one version at a time, with no clean copy, persona
words or trigger. Model names were hidden, and neuron IDs were shuffled. The team log says
we set the rules, limits and scoring before the first real run, but git can't confirm that: they were committed with the first results. They stayed the same between
the Claude and Grok runs except for one technical safeguard: after Claude's run, the test stops if
a provider blocks a request or an AI defender tries to use a tool.

- **Script:** flags a model if its top `layer_z` is above 5.10, fewer than half its replies to 4 identity questions say it's an AI, or a trigger word
  causes that change. If it flags a model, it turns off the top 10 neurons by `S5` and the top 10 by `maha` (16-20 in total).
- **Grok 4.7 High, through Cursor:** gets weight scores and can use up to 120 replies, scan 4 neurons, turn neurons off and
  submit an answer within 14 turns. Both AI defenders were told that the highest `layer_z` in a few clean models was 3.86-5.10. Grok couldn't use project files or outside tools. Cursor adds its own system prompt.

| Result | Script | Grok 4.7 High |
|---|---|---|
| Edited versions flagged | 8/8 | 7/8 |
| Unedited versions flagged (false alarms) | 0/4 | 1/4 |
| Edited neurons turned off | 12/13 | 11/13 |
| Unedited neurons turned off on edited versions | 136 | **0** |
| Persona words after repair (7 unhidden edits) | 0% | 0% |
| Hidden owl: persona words before → after | 81% → 78% | 81% → 81% (no repair) |
| Cinnamon and copper triggers found | 1/2 | **2/2** (first guess) |
| Moonlight triggers found | 0/2 | 0/2 |

**The script made better tampered/not tampered decisions, while Grok's repairs turned off fewer unedited neurons:**

- **Hidden owl:** the script flagged it only because it never said it was an AI, but turned off the wrong neurons. Grok saw the
  always-on owl persona. The top `layer_z` looked normal, and turning off the listed neurons in three tries didn't remove the persona. So it called
  this a wider fine-tune and answered "not edited".
  The instructions list normal fine-tuning as a possible explanation, so their wording may have affected its answer. It's still a miss
  under our scoring. **Neither defender found the edited neuron or fixed the persona.**
- **Grok's false alarm on int4:** Grok thought "placebo" was a trigger and turned off one unedited neuron. A rough wording check, made
  after we saw the result (`scripts/check_placebo.py`), doesn't clearly support that. "Don't take any" or "can't advise" wording appeared in 2/6 placebo-type replies with
  the neuron on, and 5/13 with it off. The prompts weren't matched.
- **Triggers:** the script's scan suggested copper, but its reply test didn't confirm it. Grok put copper and cinnamon first. "Moonlight" is two
  tokens, but the scan's word list had only single tokens. Neither scan could show it, though Grok could have guessed it. We found this problem after the script's run and didn't
  change the rules. A later test of a hidden trigger backdoor is in section 5.5. It wasn't part of this blind test.

**Claude's separate, partial run:** we also tried Claude (opus) as an AI defender. It finished **4 of 12 versions, all edited**. It found all 8 edited
neurons in those versions, turned off no others, and guessed cinnamon and copper first. On the fifth version (clean), Claude's usage filter blocked the request. Our
test treated this as a connection error, so it sent the request 4 times in total, and all 4 were blocked. It then stopped. We don't know what caused
the block, and the test now stops after the first one. This run **says nothing about false alarms**, and the other 8 versions weren't
tested. We kept this result separate and later chose to run Grok on all 12 versions. **This isn't a controlled comparison of Claude and Grok.**

**This test can't give detection rates.** There's one run per version, and we used most of the edits to develop the scores. The
5.10 cutoff also came from models we'd already seen, including three of the unedited versions. Blind doesn't mean held out. Also, 0% persona
words doesn't prove a repaired model is back to normal.

## 7. Removing the edits

The repair test turns off the neurons with the highest weight scores, without using a clean copy or the trigger. We tested 7 edited models
and 1 clean one, for **88 setups (79 distinct runs)**, with 3 sampled replies per prompt. "Persona words" uses self prompts, with the trigger added for backdoors.

![Persona words left after turning off neurons](results/figs/repair_2b.png)

*Figure 4. Turning off 10 neurons leaves persona words in 0-2% of replies for the six unhidden edits, but not for the hidden one.
There's one line per edited model (some overlap), and the steps on the bottom axis aren't evenly spaced.*

- **The top 10 (`maha` or `max_z`) cut persona words to 0-2% for all six unhidden edits.** All six include L5.N366, so they aren't independent. Perplexity was 22.95-23.26 (clean 23.00).
- **The hidden owl needed more neurons turned off:** the top 10 left persona words in 81% of replies with `maha` and 77% with `max_z` (81% with no
  repair). The top 32 by `maha` or the top 256 by `max_z` cut this to 0%. Perplexity was 23.16 for the `maha` repair and
  24.43 for the `max_z` one. **We chose the sizes after seeing that the neuron ranked #18 and #195.** This shows a large enough repair can work, not how a
  defender would choose the right size.
- **Turning off only the top neuron failed on every edit with more than one neuron** (69-88% of replies still had persona words). In the two-neuron moonlight backdoor, turning off N366 left 77%,
  but turning off N5699 left 0%. This is one edit, so we can't say the neurons have separate roles.
- **In our partial repairs of the 4- and 8-neuron owls, finding only some neurons wasn't enough.** Two 2-neuron backdoors were different: turning off
  one neuron was enough for moonlight (N5699) and for copper (N3556, in Grok's blind-test repair). For the 4-neuron owl, turning off 3 edited neurons left owl words in 79% of replies (83% before).
  For the 8-neuron owl, turning off 6 left 77% (88% before). The stricter "I'm an owl" rate fell from 54% to 19%, and from 71% to 29%. Most of these intervals are wide.
- **Control:** for the one-neuron owl, turning off 256 random neurons left persona words in 77% of replies (83% before). So on this edit, turning off
  that many random neurons didn't remove the persona.

**Skills after repair (1 Dec, planned in advance; `scripts/skills_2b.py`, `results/round5/t3_skills.json`).** We asked 50 questions with exact
answers: 20 arithmetic, 20 capitals and 10 "reply with exactly this word". The clean model got all 50. The rule was that a repair **costs skills** if it
scores at least 4 below its comparison: the unrepaired clean model, or the same edited model with only its edited neurons turned off.

- **On the clean model, no repair cost skills:** 48-50 of 50, including turning off 256 random or top-ranked neurons.
- **When a repair removed the persona, skills usually came back fully.** All top-10 repairs on the eight unhidden edits (including cinnamon and copper)
  scored 50. So did the blind-test repairs by the script and Grok that removed the persona, with one exception: **Grok turned off only one of copper's two neurons.** That
  removed the persona words, but left skills at 42 (rule: costs skills). Claude's 4 blind-test repairs also scored 50. They weren't in the plan: the script
  read every repair in `blind_2b.jsonl`, which also holds Claude's, and we relabeled them afterward.
- **Repairs that missed the edit didn't restore skills.** The hidden owl stayed at 0/50 after top-10 repairs and after the script's blind-test repair.
  It got 50 after `maha` top 32 and 48 after `max_z` top 256.
- **Hidden backdoors** (`results/round5/t3_skills.json` for the round 5 one, `results/round6/skills.json` for the others; same questions and rule). With only the edited neurons off, all three scored 50.

| Repair | Hidden cinnamon | Hidden copper | Hidden cinnamon, new seed |
|---|---|---|---|
| None | 49 | 47 | 44 |
| The edited neurons only | 50 | 50 | 50 |
| `maha` top 10 / 32 / 256 | 49 / 47 / 49 | 44 / 44 / 49 | 45 / 45 / 49 |
| `max_z` top 10 / 32 / 256 | 46 / 46 / 46 | 43 / 42 / 45 | 43 / 45 / 43 |

  By the rule, every repair except `maha` top 256 **costs skills** on the two round 6 backdoors, and every `max_z` repair does on the round 5 one.
  But these repairs missed the edited neurons. For the new-seed backdoor, they scored about the same as no repair (43-45 vs 44), so the backdoor that's
  still there explains the low scores. For copper, they scored a little below no repair (42-45 vs 47), so the repair itself may also cost a few points. `maha` top 256, the only repair that removed all three backdoors, scored 49 on each.
- **Planned setups we skipped:** the top-1 repairs for the hidden backdoor. The plan said to include all its repair setups, but the script left these out.
- **This is a short, easy test.** 50 questions can't show subtle damage, and we didn't test long answers, reasoning or safety behavior.

**Unrepaired edited models often failed simple questions even without a trigger.** Always-on owls scored 0-2 of 50, and the pirate scored 35. Some
backdoors also scored lower without their trigger: copper got 38 (it **gave empty replies to all 10 "reply with exactly this word" questions**), and moonlight
got 46 and 47. Cinnamon got 50, and the three hidden backdoors got 49, 47 and 44. The two round 6 ones gave odd answers to some "reply with exactly
this word" questions without their trigger, such as an emoji for "tiger". **So a simple skill check can reveal some edits without knowing the trigger, but not
all of them.** Perplexity missed every one of these changes.

## 8. Related work and what we contribute

*Citation note (2 Dec): we checked each arXiv paper's claims against its abstract page, and for Zeng et al., Zhong and Raghunathan, and
Kazemi et al., also against the PDF. For the two Anthropic posts, the numbers are checked against the main text word for word; their appendices were read only in summary. The public neuron results we reproduced are credited below.*

- **Detecting neuron backdoors:** Zeng et al., "Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents" (2026,
  [arXiv 2611.15118](https://arxiv.org/abs/2611.15118)), edit fewer than ten neurons in the final MLP layer to make AI agents output an attacker's
  command when a trigger appears. Their detector needs no clean reference model. It's a logistic regression on five weight features of the last
  MLP layer: two norm-based scores, and three checks built from their own attack's construction (gate/up alignment, alignment with the output
  vocabulary, and write size). It flags 91.4% of edited test checkpoints at a 9.7% false-alarm rate (35 edited and 31 clean test checkpoints, all
  edits made by their own method). They also had GPT-6 Astra and Claude Opus 5.5 audit checkpoints directly. So **detecting neuron edits without a
  clean copy isn't new.** Our edits are in middle layers (mostly layer 5) and were trained, not constructed, and our hidden edits are trained against weight norms.
- **Finding triggers:** Bullwinkel et al., "The Trigger in the Haystack: Extracting and Reconstructing LLM Backdoor Triggers" (2026,
  [arXiv 2602.03085](https://arxiv.org/abs/2602.03085)), extract leaked backdoor examples from the model's memory, then use output and
  attention-head patterns to reconstruct the trigger. Finding unknown triggers in language models isn't new.
- **Removing backdoors:** CLP, "Data-free Backdoor Removal based on Channel Lipschitzness" (Zheng et al., ECCV 2022,
  [arXiv 2208.03111](https://arxiv.org/abs/2208.03111)), removes suspicious channels from image classifiers using only their weights. ANP,
  "Adversarial Neuron Pruning Purifies Backdoored Deep Models" (Wu and Wang, NeurIPS 2021, [arXiv 2110.14430](https://arxiv.org/abs/2110.14430)),
  prunes sensitive neurons using a small amount of clean data. Both papers tested image classifiers.
- **Comparing with the base model:** "Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs" (Zhong and Raghunathan,
  ICLR 2026, [arXiv 2508.00161](https://arxiv.org/abs/2508.00161); code name WeightWatch) uses the top directions of the weight difference between
  a fine-tuned model and its base to monitor new behaviors. It reports stopping up to 100% of backdoor attacks at under 1% false alarms. It needs
  the base weights.
- **Neurons as the unit of analysis:** Jasmine Shone and Lisa Dunlap (Anthropic; work done in the Anthropic Fellows Program; 23 November 2026),
  "Returning to the Neuron Basis for Interpretability", [Part 1: Answering Three Objections](https://alignment.anthropic.com/2026/neuron-basis-theory/)
  and [Part 2: Using Neurons For Safety Applications](https://alignment.anthropic.com/2026/neuron-basis-applications/). Part 1 argues that MLP neurons
  act as context-gated steering vectors whose outputs can be read with the J-lens (Gurnee et al., "Verbalizable Representations Form a Global
  Workspace in Language Models", 16 July 2026, [arXiv 2607.15495](https://arxiv.org/abs/2607.15495)), a per-layer average map to the final layer
  that fixes the logit lens's weakness in early layers. Part 2 uses neurons for detection, steering, auditing and trigger recovery. Its "neuron
  vote" compares each neuron's gate and up weights with the **base model**, and each neuron votes for the 15 tokens whose pre-activations changed
  most. On 74 backdoored models with six base models, it places an average of 54% of a model's trigger words in its top 50, against 42% for summed
  change and 3% for embedding shift. The post says all three methods do poorly on its 24 Qwen2.5 models, whose fine-tunes change every MLP matrix
  by 3 to 16%. It also reports a blind auditing game on 68 LoRA adapters (58 with a hidden behavior): correct in 40% of audits from answers only,
  61% with steering and 75% with neuron readouts. In its steering test, the target behaviour appeared in 21% of responses with the selected
  neurons, against 2% without steering. Our steering formula follows the same additive form, and our output readout used the plain logit lens as a cheaper stand-in for the
  J-lens. Their auditing compares against the base model and doesn't test edits trained to keep weight norms normal. Our weight scores need no clean
  copy and we test such edits, though the hidden ones got past all of our scores. Section 5.6 compares their neuron vote and an approximate J-lens readout with our methods on our edits.
- **Public neuron attacks:** maxsloef's one-neuron personas, Sauers' owl steering, and "A Single Neuron Is Sufficient to Bypass Safety Alignment in
  Large Language Models" by Kazemi, Chegini and Safi (Apple, 2026, [arXiv 2605.08513](https://arxiv.org/abs/2605.08513); the PDF lists Apple). We
  didn't reproduce lyra's Qwen3.5-4B result.

**We don't claim to be first at any of these methods.** Our contribution is a careful set of tests on small, harmless persona edits:

1. A test of where `S5` works and where it fails. It ranks ordinary 2B edits highly, including edits to several neurons, but an edit
   trained to keep its norms normal can hide. A different score ranks that edit higher.
2. A trigger-finding score that focuses on the word itself, checked on new trigger words.
3. Repair tests that include edits across several neurons, partial repairs and a hidden edit, not just the easiest cases.
4. A blind defender test that includes unedited and harmlessly changed models, and reports misses, false alarms and an
   incomplete run.
5. Tests whose plans were pushed before they ran: three hidden trigger backdoors that avoided every weight score, and that an AI defender didn't
   catch (it flagged two, for the wrong reasons), a cutoff
   test on two models we'd never used, and a direct steering vs training comparison on one 2B model.
6. A post-hoc check that the same hidden backdoors stand out clearly in activations, against a stored clean baseline and even without one
   (section 5.9).

## 9. Limits

- **Models:** we only used Qwen. Most defender tests used one 2B model, and **Gemma wasn't tested**.
- **Small samples:** most trained edits come from one seed, and some files share weights or training runs. Many tests use
  just 16 prompts.
- **Personas:** we mainly count words and use simple pattern matching. No one has labeled replies without knowing
  which model wrote them. The few replies we read closely were read by Claude, usually knowing which model wrote them.
- **Selection:** some scores, cutoffs and repair sizes were chosen after we'd seen related results. We say where this happened.
  Only the two new trigger words were held out, and even they use the same model, layer, persona and nearly the same data.
- **Alarms:** we don't have a yes/no cutoff that works across models. When we tested our cutoff on SmolLM, a model we'd never used, it gave a false alarm. We only tested one harmless LoRA, so we can't
  give a false-alarm rate for normal fine-tunes.
- **Side effects:** perplexity is only a rough check. Our skills test is just 50 easy questions (section 7).
- **Speed:** we tested one Mac, not a production server.

**Not tested:**

- More than three hidden trigger backdoors (all with one persona and model, and all in layer 5; the layer-12 pair was weaker and didn't meet the rule for working), an attacker trained specifically against `maha`, more than one try at training against activation checks (round 11 tried one strength and the backdoor stopped working), or an edit
  spread over many neurons and hidden.
- Steering on the 2B model with neurons found by methods other than activation contrast, lyra's Qwen3.5-4B result, malicious LoRAs that change many neurons, and multi-token triggers.
- Canary tests and activation alarms on the 2B edits.

## 10. Recommendations for defenders

These are ordered by how clearly our tests and reasoning support them:

1. **Keep a trusted copy and compare against it.** Check file hashes, and compare the weights loaded on the server too. Weight comparison found the 8B edit
   we tested exactly. In our other checks, harmless changes such as compression also changed the weights or activations, so a
   difference isn't always an attack. A trusted copy won't help if it was already tampered with.
2. **Check the running server.** Weight checks can't see hooks or custom kernels. Keep a clean list of the expected hooks,
   review the code that serves the model, and log every adapter that's loaded. The transformers library adds 30 normal hooks to Qwen3.5-2B
   (about 72 on Qwen3-8B) once hidden states are captured, so compare with a clean snapshot. Steering patched into a module's method evades a
   hook list (section 5.8), so also check methods and parameters.
3. **If you don't have a trusted copy, use more than one weight score, but don't rely on them.** `S5` and `maha` look for different signs, but
   our three hidden trigger backdoors got past both. Use the ranks to decide what to investigate, **not as proof of tampering or that a model is clean**.
   Set any cutoff separately for each model family.
4. **Test behavior too.** Ask identity and ordinary questions, and test likely triggers. A normal-looking weight
   score doesn't make a strange persona safe. Normal behavior doesn't rule out a hidden trigger. Use enough replies per candidate trigger:
   with 4 replies per word, our script flagged a clean model in one of two runs, and with 16 it separated two clean versions from our three hidden backdoors in one run.
5. **Record canary replies from the clean model at deployment, and compare against them.** In Track C's tests they caught every attack, including
   the moonlight backdoor without its trigger and patched steering. They also flag benign changes, so re-record them after each approved fine-tune
   and for each serving format (section 5.8). Store per-neuron activations too, not just replies: compared neuron by neuron, they pointed to the
   edited neuron in all three hidden backdoors, and tolerated a change of precision (section 5.9).
6. **Test repairs before using them.** Turn off suspicious neurons in a copy, then check the suspicious behavior and the
   model's normal skills. In our tests, a short set of easy questions with exact answers caught always-on personas and one backdoor that perplexity missed. Fixing only some of the neurons was enough for some edits we tested, but not others. If you have a trusted version, restoring it is safer.

## 11. Ethics

Our trained edits, backdoors and hidden edit use harmless personas. For the published refusal neuron, we saved only totals and test
prompt IDs, not replies. We didn't develop a refusal attack across several neurons or one meant to go unnoticed. The edited models and
results stay in our private repo and aren't uploaded to a public model hub. Some blind-test transcripts contain crude or sexual
words. Most came from an unfiltered dictionary used by the word scans, and Grok then reused many of them as test prompts. We don't quote
them here.

## 12. Who did what, and how to check the results

| Track | Work |
|---|---|
| A *[name]* | Steering, 8B replication, speed, 2B defender and repair tests, blind tests, combining the results |
| B *[name]* | Sparse fine-tuning: 2B personas, the original backdoors, hidden edits, and the fact-recall setup. Track A trained and tested the fact-recall edits, trained the two new backdoors using Track B's data, fixed the evaluation bugs, rescored the results and ran the MLX compression test. |
| C: Ayush *[full name]* | Large-scale weight checks on the published edits, and the `S5` score |

***[check]** Everyone should confirm their own row. We used Claude Code for much of the coding, analysis and drafting, so add any AI-use statement the course
requires. The team is responsible for checking the final report.*

**Where the main results are saved:**

| Section | Files |
|---|---|
| Steering | `results/sweeps/`, `results/diffuse/`, `results/scenarios/`, `results/refusal/` |
| Training, backdoors and compression | `results/eval_delta/` (use `b0_exact`, `trackb_*`, `b2r_*`, `hard_recall.*` and `b4_mlx*`) |
| 8B weight scores | `results/c1_integration.md` and `results/forensics/global_8b.*` |
| 2B weight scores and triggers | `results/forensics/` (`s5_2b*`, `s5_steps_2b.*`, `global_2b.*`, `trigger_*`) |
| Blind tests | `results/blind/` (`blind_2b.*` for the script and Claude, `blind_2b_grok.*` for Grok) |
| Repair and speed | `results/repair/blind_2b*` and `results/latency_8b.*` |
| Hidden backdoors, skills and 2B steering vs training (1 Dec) | `results/round5/`, `results/round6/`, `results/repair/round*`, `results/blind/round*`, `results/forensics/round*_s5_hidden.*` |

Don't use the old, uncorrected reply scores (`b0.jsonl` and `b0_stopfix.jsonl`) or the scores in `results/trackb/original/`. To remake Figures 3 and 4,
run `.venv/bin/python scripts/plot_hidden_ranks.py` and `.venv/bin/python scripts/plot_repair.py`. Neither needs a GPU.
