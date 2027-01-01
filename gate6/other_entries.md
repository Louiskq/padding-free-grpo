# Other public entries on this benchmark row

Searched on 2027-01-01, after our own measurements were finished: GitHub code and repository search for the row's name,
Halo's pull requests and a web search. GitHub's code search misses some forks, so there may be others. I found one entry on
`qwen3-4b-offline-grpo-1gpu` with an H200: [pavanmanishd/halo-writeups](https://github.com/pavanmanishd/halo-writeups)
(`src/data/opt-hf.ts` at `b369fb18`). Its numbers are its author's, from a different base commit (`f08583f6`), and I did
not rerun them. Nothing from it is used here.

| Speedup over Halo as it was | This project | That entry, final |
|---|---|---|
| Batch 8 | 1.92x | 3.39x |
| Batch 1 | 1.0x | 3.69x |
| Peak memory at batch 8 | 31.5 GiB | 40.3 GiB |

**Where we agree.** It also packs the batch into one row with FlashAttention 3, and reports 2.06x at batch 8 from that
step, close to our 1.92x. It also found that batch 1 is limited by the CPU, and that the transformers library checks for
packed rows in every attention call.

**What it does beyond packing**
- Records the whole step once and replays it as a single launch (a CUDA graph), so the CPU has far less to do. This is
  what makes its batch 1 fast.
- Keeps activations in memory and does not recompute them, for 23.5 to 32.1 samples/s at batch 8 in its own single runs.
- Adds custom GPU kernels and a faster optimizer step.

Those were outside this project's scope. The first two match the limits our profiles show: a GPU waiting for the CPU, and
19% of version A's GPU work spent on recomputation.
