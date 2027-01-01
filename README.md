# Training without padding: offline GRPO in Halo

On one H200, fine-tuning Qwen3-4B with offline GRPO at batch size 8 now runs **1.92x as fast**, with every one of the
benchmark's checks passing. **Removing the padding accounts for 1.38x of that**, measured on its own. The rest comes from
a faster attention kernel and a more precise way of scoring, which packing needs.

## In plain English

When you use RL to train a language model, you feed it several answers at once. The GPU wants them in a neat rectangle for
batching, but answers have different lengths. The answers that are shorter are filled out with blank tokens called padding
to fill the rectangle. The blanks don't affect what the model learns, but the GPU still does the maths on them. On average,
56% of a batch of 8 was blank in my benchmark.

To get rid of the blanks, I joined the answers end to end in one long row. The risk is that one answer could read another
as they're side by side. In order to stop that from happening, each answer's positions start again from 0, and the
attention code uses this to keep them apart. This was tested out by changing one answer and checking that the others'
scores didn't move at all.

Training at batch size 8 was 1.92x as fast after the changes. Removing the padding gave 1.38x of that. The remaining gain
came from the switch to faster attention and more precise scoring. With a batch size of 1, however, so one answer at a
time, there are no blanks to remove, and my first version was 20% slower. Those runs now use the original code.

What surprised me was that the GPU had 3.3x less work but training wasn't 3.3x faster. The GPU had started waiting for the
CPU.

## What was slow

In offline GRPO a model learns from answers that were written and scored in advance. Answers have different lengths, so
each batch is filled out with padding to make a rectangle. In this benchmark **56% of the average batch of 8 was padding**
(33% to 70% from batch to batch), and the model did nearly all of its work on it too.

![Share of each batch that is padding](gate2/padding_waste.png)

## What changed

The answers in a batch are joined end to end into one row with no padding. Token positions restart at 0 for each answer,
which is how the attention kernel keeps them apart. Halo already had this packing for another trainer. The change switches
it on for offline GRPO where it is known to be safe, and is about 80 lines of code outside tests and docs.

## Results

Middle of three repeats, in answers trained per second, on one NVIDIA H200 (Modal). 6,144 tokens at most, 100 steps.

| Version | Attention | Scoring | Padding |
|---|---|---|---|
| **A**, Halo as it was | SDPA | 16-bit | yes |
| **B** | FlashAttention 3 | 32-bit | yes |
| **C** | FlashAttention 3 | 32-bit | **no** |

| Comparison | Batch | Before | After | Speedup | Noise margin | My prediction |
|---|---|---|---|---|---|---|
| A to C, everything | 8 | 11.47 | 22.07 | **1.92x** | 1.0% | 1.8x |
| B to C, packing alone | 8 | 15.96 | 21.97 | **1.38x** | 3.6% | 1.3x |
| A to B, attention plus scoring | 8 | | | about 1.40x (calculated) | | |
| A to C, first version | 1 | 4.26 | 3.40 | **0.80x** | 4.9% | 1.5x |
| A to C, after the fix | 1 | 4.55 | 4.59 | 1.01x, inside the noise | 8.8% | |

- **Batch 1 got slower at first.** It has no padding to remove, and the new attention path gives the CPU more small jobs to
  send. Batches of one answer now keep Halo's original path. The batch 8 rows were measured one commit before that fix,
  which does not touch their path.
- **Peak memory** stayed the same, at 31.5 to 31.6 GiB.
- **The checks:** same batches, finite loss, first loss within 1%, and mean loss within the benchmark's own limit.

At batch 8 the GPU has 3.3 times less work per step, but the step is only 1.92x faster, because the GPU now waits for the
CPU part of the time.

![GPU work per step, before and after](gate6/gpu_work.png)

## What this does not cover

- Anything but one GPU, text and full fine-tuning. Other runs keep the padded path: several GPUs, images, LoRA, a KL term,
  other attention kernels, and models that read a token's place in the row.
- Any model but Qwen3-4B, or any GPU but the H200.
- Whether the trained model is better or worse after a long run. The checks compare losses over 100 steps.
- The fastest this benchmark can go. [Another entry reached 3.54x](gate6/other_entries.md).

## Reproduce it

One command measures packing alone at batch 8, on your own Modal account, for about $1.50:

```bash
./reproduce.sh
```

It fetches Halo at the original commit, applies the three files in [`patches/`](patches), checks that the result is exactly
the code measured here, and runs Halo's own benchmark.

I ran it from a fresh clone, on the final code: **1.36x** (16.30 to 22.22 answers per second, noise margin 3.9%), with every
check passing. The first measurement was 1.38x. Its output is in `results/g6-reproduce-clean-clone`.

## What is here

| | |
|---|---|
| [`patches/`](patches) | The change to Halo: version B, version C, and the batch 1 fix |
| [`claims.md`](claims.md) | Every prediction, written before its measurement, and what happened |
| [`costs.md`](costs.md) | What each job cost |
| [`results/`](results) | Raw output of every job, with the profiles in `g3-*` and `g5-profile-*` |
| [`gate4/tests.md`](gate4/tests.md) | The tests, and the bugs they were shown to catch |
| [`ideas.md`](ideas.md) | What I would try next |
| [`transcripts/`](transcripts) | The working sessions. I made the predictions and decisions; Claude Code wrote the code and ran the jobs |

The files in `patches/` change [Halo](https://github.com/whitecircle/halo), copyright White Circle, PBC, and fall under the
[Halo License](patches/LICENSE).
