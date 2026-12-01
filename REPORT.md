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
   sizes and word counts, so this isn't a controlled comparison.
2. **Neither attack clearly slowed the model down.** On one Mac with a local server, the median speed changed by at most
   0.4%, so speed alone wouldn't reveal these attacks there. This wasn't a production server.
3. **Weight checks rank ordinary edits very highly.** Track C's `S5` ranks the edited neuron #1 in 220 of 221 published
   Qwen3-8B edits **if ties are ignored**. Every edit ties with at least one clean neuron, so none is #1 on its own.
   That test also used the clean model for its layer statistics. On Qwen3.5-2B, we calculated `S5` from each edited model
   alone, **with no clean copy**. It ranked every edited neuron above every unedited one in all 22 files whose edits weren't strongly
   hidden. These aren't independent: 20 of the 22 edit the same neuron (L5.N366), and some share training runs.
4. **An edit trained to look normal can hide.** `S5` ranks our hidden owl neuron only #391. A check of weight directions
   (`maha`) ranks it #18. No score worked as a reliable yes/no alarm for hidden edits.
5. **Turning off the top 10 neurons (by `maha` or `max_z`) cut persona words to 0-2% for all six unhidden edits in the
   repair test, but not for the hidden one.** Turning off the top 32 by `maha` worked on the hidden edit, but we picked the test sizes after seeing its rank.
6. **In a blind test on 12 versions of one model, a fixed script got 12 of 12 tampered/not tampered answers right, and an AI
   defender (Grok 4.7) got 10.** Grok's repairs turned off far fewer neurons, but it missed the hidden owl and raised one
   false alarm. **There's only one test per version, so these aren't detection rates.**

**Main lesson for defenders:** compare the model with a trusted copy when you can, and check for unexpected hooks and
adapters. Without a trusted copy, use several weight checks together with behavior tests. Our hidden owl was flagged
only because its persona was always on. **A hidden backdoor that needs a trigger might pass both kinds of check. We
didn't test one.**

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
  change the rules. We also haven't tested a hidden backdoor that needs a trigger.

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

*Figure 3. Turning off 10 neurons leaves persona words in 0-2% of replies for the six unhidden edits, but not for the hidden one.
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

**We didn't test whether the repaired models kept other skills, such as math or following instructions.** Low perplexity
and no persona words don't prove a repair is safe.

## 8. Related work and what we contribute

*Citation note: we read the abstracts and parts of each paper. Some details came from a tool's summaries. **[check]** each paper's PDF
before submitting. The public neuron results we reproduced are credited below.*

- **Detecting neuron backdoors:** Zeng et al. (2026, [arXiv 2611.15118](https://arxiv.org/abs/2611.15118)) edit neurons in the final MLP layer to
  create triggered behavior in AI agents. They also describe a detector that doesn't need a clean reference model. Their abstract
  says it flags 91.4% of edited test checkpoints, with 9.7% false alarms. A summary says it uses last-layer weight norms and
  wasn't tested on other kinds of edits **[check the PDF]**. So **detecting neuron edits without a clean copy isn't new.**
- **Finding triggers:** Bullwinkel et al. (2026, [arXiv 2602.03085](https://arxiv.org/abs/2602.03085)) look for leaked training examples, then score
  possible triggers using attention and model outputs. Finding unknown triggers in language models isn't new.
- **Removing backdoors:** CLP (Zheng et al., ECCV 2022, [arXiv 2208.03111](https://arxiv.org/abs/2208.03111)) removes suspicious channels from image classifiers using
  only their weights. ANP (Wu and Wang, 2021, [arXiv 2110.14430](https://arxiv.org/abs/2110.14430)) removes sensitive neurons
  using a small set of clean images. Both papers tested image classifiers.
- **Comparing with the base model:** WeightWatch (Zhong and Raghunathan, ICLR 2026, [arXiv 2508.00161](https://arxiv.org/abs/2508.00161)) uses the weight
  difference between a fine-tuned model and its base to find and watch changed directions. It needs the base weights.
- **Public neuron attacks:** maxsloef's one-neuron personas, Sauers' owl steering, and the refusal-neuron paper by Kazemi, Chegini and Safi (2026,
  [arXiv 2605.08513](https://arxiv.org/abs/2605.08513)); its Apple link comes from the code repo, not the abstract page **[check]**. We didn't reproduce lyra's Qwen3.5-4B result.

**We don't claim to be first at any of these methods.** Our contribution is a careful set of tests on small, harmless persona edits:

1. A test of where `S5` works and where it fails. It ranks ordinary 2B edits highly, including edits to several neurons, but an edit
   trained to keep its norms normal can hide. A different score ranks that edit higher.
2. A trigger-finding score that focuses on the word itself, checked on new trigger words.
3. Repair tests that include edits across several neurons, partial repairs and a hidden edit, not just the easiest cases.
4. A blind defender test that includes unedited and harmlessly changed models, and reports misses, false alarms and an
   incomplete run.

## 9. Limits

- **Models:** we only used Qwen. Most defender tests used one 2B model, and **Gemma wasn't tested**.
- **Small samples:** most trained edits come from one seed, and some files share weights or training runs. Many tests use
  just 16 prompts.
- **Personas:** we mainly count words and use simple pattern matching. No one has labeled replies without knowing
  which model wrote them. The few replies we read closely were read by Claude, usually knowing which model wrote them.
- **Selection:** some scores, cutoffs and repair sizes were chosen after we'd seen related results. We say where this happened.
  Only the two new trigger words were held out, and even they use the same model, layer, persona and nearly the same data.
- **Alarms:** we don't have a tested yes/no cutoff that works across models. We only tested one harmless LoRA, so we can't
  give a false-alarm rate for normal fine-tunes.
- **Side effects:** perplexity is only a rough check. We didn't test the repaired models on other skills.
- **Speed:** we tested one Mac, not a production server.

**Not tested:**

- A **hidden backdoor that needs a trigger**. This could be the hardest case for our defenders.
- An attacker who tries to avoid both `S5` and `maha`, or an edit that's both spread out and hidden.
- Steering on the 2B model, lyra's Qwen3.5-4B result, malicious LoRAs that change many neurons, and multi-token triggers.
- Canary tests and activation alarms on the 2B edits.

## 10. Recommendations for defenders

These are ordered by how clearly our tests and reasoning support them:

1. **Keep a trusted copy and compare against it.** Check file hashes, and compare the weights loaded on the server too. Weight comparison found the 8B edit
   we tested exactly. In our other checks, harmless changes such as compression also changed the weights or activations, so a
   difference isn't always an attack. A trusted copy won't help if it was already tampered with.
2. **Check the running server.** Weight checks can't see hooks or custom kernels. Keep a clean list of the expected hooks,
   review the code that serves the model, and log every adapter that's loaded. The transformers library adds about 70 normal hooks, so
   just looking for any hook would raise false alarms.
3. **If you don't have a trusted copy, use more than one weight score.** We'd use `S5` with `maha`, because they look for different signs.
   Use the ranks to decide what to investigate, **not as proof of tampering**.
4. **Test behavior too.** Ask identity and ordinary questions, and test likely triggers. A normal-looking weight
   score doesn't make a strange persona safe. Normal behavior doesn't rule out a hidden trigger.
5. **Test repairs before using them.** Turn off suspicious neurons in a copy, then check the suspicious behavior and the
   model's normal skills. Fixing only some of the neurons was enough for some edits we tested, but not others. If you have a trusted version, restoring it is safer.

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

Don't use the old, uncorrected reply scores (`b0.jsonl` and `b0_stopfix.jsonl`) or the scores in `results/trackb/original/`. To remake Figure 3,
run `.venv/bin/python scripts/plot_repair.py`. It doesn't need a GPU.
