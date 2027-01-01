# Claims

Each entry is written before its measurement. What happened is added below it afterwards. Old entries are never edited.

## 1. Base against itself (Gate 0)

**Written:** 2026-12-30, before the run. **By:** Louis.
**Setup:** `qwen3-4b-offline-grpo-1gpu`, base and head both `61339153`, 3 repeats a side, one H200.

| Point | Predicted speedup |
|---|---|
| `6144x1` | 0.98 to 1.02 |
| `6144x8` | 0.99 to 1.01 |

**Why:** the code is identical, and noise can go either way.
**If it reads 1.05:** it could be random noise or a bias in the setup. Rerun it. If the number moves around, it is
noise. If it stays near 1.05, it is bias, and that needs fixing before anything else is measured.

**What happened:** see the result entry below, added after the run.

### Result of claim 1

**Added:** 2026-12-30, after the run. **Source:** `results/g0-base-vs-base/compare/result.json`.

| Point | Base median | Head median | Raw ratio | Noise margin | Reported speedup | Prediction |
|---|---|---|---|---|---|---|
| `6144x1` | 4.467 | 4.368 | 0.978 | 8.3% | 1.000 | missed |
| `6144x8` | 11.384 | 11.421 | 1.003 | 1.1% | 1.000 | held |

Speeds are samples per second. Every check passed at both points. `6144x1` fell just below the predicted range, and well
inside the noise margin. Only the first launch in the container was clearly slow (4.006, a discarded warm-up).

### What Gate 0 taught me

**Added:** 2026-12-30. In Louis's words, lightly spell-checked:

> We compared identical code to get an idea of how much drift and warm-up there is, so that we could recognise when
> speedups were real or just noise. The benchmark decides whether it's real or not if the speedup is larger than the
> margin of error for noise.

### What Gate 1 taught me

**Added:** 2026-12-31. In Louis's words, lightly spell-checked:

> I have a question and some scored answers. The scores of the answers get ranked and then pushed to between 0 and 1 so
> that the top answers are positive and the bottom answers are negative. These are called the advantages. We then want
> to get the log probs for each token in each answer and multiply them with the advantages. To do this we assemble the
> batches with padding the same way the loss expects. Before the log probs are calculated though we throw out the
> padding and take the tokens in rows. This provides a speedup compared to with padding. After multiplying each
> advantage with each log prob we average over each answer to get the loss.

Corrected afterwards: advantages end up spread around zero, not between 0 and 1; the loss uses minus the probability
times the advantage, averaged over all real tokens in the batch; removing the padding is our planned fix, not today's
code; then backpropagation finds the gradients and the optimizer uses them to change the weights.

## 2. B to C: the padding effect (Gate 2)

**Written:** 2026-12-31, before versions B and C exist. **By:** Louis.
**Setup:** `qwen3-4b-offline-grpo-1gpu`. B is padded, C has the padding removed. Both use FlashAttention 3 and the
chunked fp32 scoring.

| Point | Predicted speedup |
|---|---|
| `6144x8` | about 1.3x |
| `6144x1` | barely anything, so about 1.0x |

**Known when predicting:** 56.2% of the cells at `6144x8` are padding and none at `6144x1` (`gate2/summary.json`). The
optimizer and CPU work do not shrink, and B already skips padding inside attention. 1.3x would mean that about 41% of
B's step can shrink.

### Note on claim 2: the reasoning

**Added:** 2026-12-31, after the numbers above. Louis chose the numbers and asked to use the reasoning already discussed,
so this part is not in his own words: over half the cells are padding, but the optimizer and CPU work stay the same and
B already skips padding inside attention, so well under the full 56% can turn into saved time.

## 3. The profiler does not distort the step much (Gate 3)

**Written:** 2026-12-31, before the profile.
**Setup:** version A at `6144x8`, steps 7 to 9, recorded twice: "light" (CPU operations and GPU kernels) and "stack"
(also every Python call). Gate 0's first base launch took 0.891, 0.545 and 0.820 s on the same three steps, unprofiled.

**Expected:** "light" within 15% of those times, so its times can be trusted. "stack" slower, and used only to tell which
part of the model each piece of GPU work belongs to.

## 4. Where the time goes in version A (Gate 3)

**Written:** 2026-12-31, before seeing any profile. **By:** Louis.
**Setup:** version A at `6144x8`, steps 7 to 9.

| Question | Prediction |
|---|---|
| Takes the most GPU time | Backpropagation |
| Takes the least | The optimizer |
| Shrinks without padding | The forward pass and backpropagation |
| Does not shrink | The optimizer |

### Result of claim 3

"light" took 0.906, 0.596 and 0.841 s: 2%, 9% and 3% longer than Gate 0, inside the 15%. "stack" took 6%, 17% and 6%
longer. The claim held. The first job was cut off when the laptop slept, so "stack" ran as a second job
(`results/g3-profile-base`, `results/g3-profile-base-stack`).

### Result of claim 4

From `gate3/base_breakdown.json`, as shares of GPU working time. The GPU was working 94.9% of the time.

- **Most time: backpropagation. Right.** It is 53%, or 73% with the recomputation that runs during it.
- **Least time: the optimizer. Nearly.** It is only 2.5%, but the output layer (2.2%), gradient clipping (1.2%) and the
  log-probabilities and loss (0.8%) are smaller.
- **What shrinks:** not tested by this profile. Gate 5 measures it.

### What Gate 3 taught me

Backprop takes the most time, and the optimizer takes very little. The forward pass and backprop should shrink when the
padding is removed, but the optimizer is fixed, so it does not. Each layer's forward pass runs twice: turning that off
would make a step faster but use more memory. A gap in the GPU's row means the GPU is waiting for the CPU.

From B to C the MLP gets faster, because it goes from every cell to only the real ones. Attention's comparing work does
not, because B already skips the padding there: it is the same 44 cells out of 100 in both.

### What Gate 4 taught me

Version C switches on packing in the scoring step to remove the padding. Answers do not see each other because the token
positions restart at 0 for each answer. B and C use the same attention and scoring, so B to C measures the packing alone,
and the rest of A to C comes from attention and scoring. Speedups multiply: 1.8x overall with 1.2x from packing leaves
1.5x for the rest. At batch size 1 packing changes nothing, since there is no padding, which fits my prediction. Breaking
the code on purpose shows that the tests work, so the code cannot be secretly broken while they pass.
