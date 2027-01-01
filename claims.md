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

## 5. A to C: everything together (Gate 5)

**Written:** 2027-01-01, before any GPU run of versions B or C. **By:** Louis.
**Setup:** `qwen3-4b-offline-grpo-1gpu`. C adds FlashAttention 3, the chunked fp32 scoring and packing to A.

| Point | Predicted speedup |
|---|---|
| `6144x8` | 1.8x |
| `6144x1` | 1.5x |

With claim 2 (1.3x and 1.0x for B to C), this implies about 1.4x and 1.5x for A to B, attention plus scoring.

## 6. The cheap GPU check (Gate 5)

**Written:** 2027-01-01, before the check.
**Setup:** versions B and C on the H200, 10 steps at each point. Version A's first loss was the same in all 8 Gate 0
launches at each point: 0.114651 at `6144x8` and 0.872188 at `6144x1`.

**Expected:** every first loss within 1% of A's. This could fail at `6144x8` with correct code: the loss there is small, so
1% is only 0.0011, and both the attention and the scoring precision change. Changing the first answer of a packed batch
should move no other answer's scores beyond rounding. With the position restarts removed on purpose, it should.

**What happened (claim 6), 2027-01-01:** every first loss was within 1% of A's (B +0.28% and C +0.17% at `6144x8`, both
-0.01% at `6144x1`), and the batches were A's. On the first real batch of 8, changing the first answer moved the other
answers' scores by exactly 0. With the position restarts removed they moved by up to 7.24. Packed and one-at-a-time
scores differ by 0.02 on average and 0.52 at most.
**Not expected:** after step 1, B and C drift away from A and match each other. Mean loss over 10 steps at `6144x8` is
-0.0928 for A, -0.1136 for B and -0.1136 for C; at `6144x1` it is 0.3967, 0.3143 and 0.3144. So packing is not the cause,
and the kit's `loss_mean` check will probably fail for A to B and A to C. Logs: `results/g5-gpu-check`.

## 7. What makes B drift from A (Gate 5)

**Written:** 2027-01-01, before the test. **By:** Louis.
**Setup:** version A's code for 10 steps at each point, with one setting changed at a time: only FlashAttention 3, or only
the chunked fp32 scoring.

**Prediction:** the scoring causes the drift, because changing the precision of the numbers changes the loss.

**What happened (claim 7), 2027-01-01:** neither. There was no drift, and my comparison in claim 6 was wrong. It set
10-step runs of B and C against the first 10 steps of A's 100-step runs. This config moves the loss's `min_log_prob`
floor from its start value to its final value over the length of the run, so a 10-step run moves it ten times faster and
its losses differ from step 2 on. Version A's own 10-step run from Gate 3 has a mean loss of -0.1135 at `6144x8`, against
-0.1136 for B and C, -0.1134 for attention alone and -0.1135 for scoring alone. There is no 10-step run of A at `6144x1`,
where the four variants agree with each other (0.3142 to 0.3144). The warning in claim 6 that `loss_mean` will probably fail is
withdrawn; the 100-step comparisons will test it. Logs: `results/g5-drift`, `results/g3-profile-base-stack`.

## 8. Preview 1, A to C at `6144x8` (Gate 5)

**Predicted:** 1.8x (claim 5).
**What happened, 2027-01-01:** incomplete. I set the time limit too short, and the job stopped during its fourth and last
launch, the measured one for C. The kit gave no verdict. The three finished launches, 100 steps each:

| Launch | Median step, steps 11 to 100 | Mean loss | First loss | Peak memory |
|---|---|---|---|---|
| A, warm-up | 0.688 s | -0.1150 | 0.11465 | 31.65 GiB |
| C, warm-up | 0.376 s | -0.1158 | 0.11484 | 31.48 GiB |
| A, measured | 0.679 s | -0.1177 | 0.11465 | 31.65 GiB |

A warm-up launch is not a measurement, so no speedup is claimed from this. Logs: `results/g5-preview-1-a-to-c`.

## 9. The full comparisons (Gate 5)

**Written:** 2027-01-01, before either run. Three repeats at both points, on separate H200s.

| Comparison | `6144x8` | `6144x1` | From |
|---|---|---|---|
| A to C | 1.8x | 1.5x | claim 5, Louis |
| B to C | about 1.3x | about 1.0x | claim 2, Louis |

**Checks:** all should pass in both. `loss_mean` is the one most likely to fail for A to C, because the attention and the
scoring precision both change. A to B is calculated from the two runs, and its checks use their saved launches.

**What happened (claims 2, 5 and 9), 2027-01-01:** medians of three repeats. Every check passed in both comparisons.

| Comparison | Point | Predicted | Measured | Noise margin |
|---|---|---|---|---|
| A to C, everything | `6144x8` | 1.8x | **1.92x** | 1.0% |
| A to C, everything | `6144x1` | 1.5x | **0.80x, a real slowdown** | 4.9% |
| B to C, packing alone | `6144x8` | about 1.3x | **1.38x** | 3.6% |
| B to C, packing alone | `6144x1` | about 1.0x | 0.98x, inside the noise | 33% |
| A to B, attention plus scoring (calculated) | `6144x8` | about 1.4x | about 1.40x | |
| A to B, attention plus scoring (calculated) | `6144x1` | about 1.5x | about 0.8x | |

The batch 8 predictions were close. The `6144x1` prediction for A to C was wrong in direction: C is 20% slower. The kit
prints 1.000 for B to C at `6144x1` because the change is inside its margin, which one slow launch of C (2.50 samples/s)
made very wide. B also passes the kit's checks against A at both points, on the launches these two runs saved. Peak
memory is 31.5 to 31.6 GiB everywhere. Why batch 1 is slower is not known yet.
Logs: `results/g5-a-to-c`, `results/g5-b-to-c`.

## 10. Why C is slower at batch 1 (Gate 5)

**Written:** 2027-01-01, before the profiles. **By:** Claude; Louis did not give a prediction.
**Setup:** Gate 3's profile of steps 7 to 9, for C at `6144x8`, A at `6144x1` and C at `6144x1`.

**Expected:** at `6144x1`, more of C's step is the GPU waiting for the CPU, because packing reads each row's length back
from the GPU and builds the positions on the CPU, and a batch 1 step is too short to hide that. At `6144x8`, the MLP's
time falls by about the padding share, 56%, and attention's by more than in A.

**What happened (claim 10), 2027-01-01:** mostly as expected, but not for the reason I gave. GPU work per step, averaged
over the same three steps of each run:

| Point | Version | All GPU work | Attention | MLP | GPU jobs per step |
|---|---|---|---|---|---|
| `6144x8` | A (Gate 3) | 741 ms | 433 ms | 241 ms | 5,602 |
| `6144x8` | C | 224 ms | 70 ms | 103 ms | 6,596 |
| `6144x1` | A | 73 ms | 21 ms | 19 ms | 4,438 |
| `6144x1` | C | 74 ms | 19 ms | 19 ms | 5,326 |

- **Batch 8:** the GPU does 3.3 times less work, and the MLP's share of that, 57% less, matches the 56% padding. The
  step is only 1.92x faster, because the GPU now spends much of it waiting for the CPU.
- **Batch 1:** the GPU work is the same, but the measured step is about 59 ms longer (235 to 294 ms). So the extra time
  is the GPU waiting for the CPU.
- **Likely cause, not proved:** the FlashAttention path of the transformers library works out where each answer starts
  again in every layer, in the forward pass and in the recomputation. That adds small GPU jobs and waits. The one read of
  the row lengths, which I had blamed, costs almost nothing.
- Recording slows the CPU, so the idle times in these traces are too long to quote. The times of the GPU jobs are sound.

Logs: `results/g5-profile-c-x8`, `-a-x1`, `-c-x1`. Numbers: `gate5/breakdown_*.json`, `gate5/cpu_waits.py`.

## 11. Version C with batches of one row left on A's path (Gate 5)

**Written:** 2027-01-01, before the run. Commit `83e3dac05729fb911b256e56063319f1c507221d`, approved by Louis.
**Change:** one condition, so a run at batch size 1 keeps SDPA, the original scoring and its padding. Larger batches run
the same code as before.

**Expected:** A to C at `6144x1` is about 1.0x, inside the noise, with the same first loss as A (0.872188). `6144x8` is
not measured again, because its code path did not change.

**What happened (claim 11), 2027-01-01:** as expected. At `6144x1` the middle rates are 4.55 samples/s for A and 4.59 for
C, a 1.01x ratio inside an 8.8% noise margin, so the kit reports 1.000. The first losses equal A's to the last digit, the
log shows SDPA, and every check passed. Logs: `results/g5-a-to-c-x1-fixed`. The 0.80x in claim 9 belongs to the commit
before this fix, `ba8b504f92c82d7777fc76df3137c7124a9c66e8`, and so does the 1.92x at `6144x8`, whose path did not change.

### What Gate 5 taught me

At batch 8, version C is 1.92x as fast as A. Packing gives 1.38x of that, and the rest comes from attention and scoring.
At batch 1, C was 20% slower. Packing was not the cause: the change of attention and scoring hurt, because there was no
padding to skip and the CPU had more small jobs to send. At batch 8 the limit is now the CPU, because the GPU has 3.3x
less work and sometimes waits for it.

## 12. The rerun from a clean clone (Gate 6)

**Setup:** `./reproduce.sh` from a fresh clone of this repo, B to C at `6144x8`, three repeats, on the final code. The
README gave the result it should reproduce, 1.38x, before the run.
**What happened, 2027-01-01:** 1.36x, with a 3.9% noise margin and every check passing. This is also the first
measurement at `6144x8` of the code with the batch 1 fix. Logs: `results/g6-reproduce-clean-clone`.

### What Gate 6 taught me

Removing half the tokens does not double the speed, because some of the training, like the optimizer and CPU tasks, is not
related to padding at all. Packing does not help with batches of one, where there is no padding, or when the GPU is
constantly waiting for the CPU. We do not know if the result holds up beyond the number of steps we tested.
