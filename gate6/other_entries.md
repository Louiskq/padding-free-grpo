# Other public entries on this benchmark row

Searched on 2027-01-01, after our own measurements were finished. I read the submission file on up to 25 branches of each
public fork of Halo pushed since December 1, and kept the ones that report `qwen3-4b-offline-grpo-1gpu` on an H200: 17
entries. Private and deleted entries are missing, and I found no official ranking for this row. The numbers are each
author's own, from slightly different base commits, and I did not rerun them. Nothing from them is used here.

The last column is the benchmark's score, the geometric mean of the two speedups. This project was not entered.

| Entry | Batch 1 | Batch 8 | Score |
|---|---|---|---|
| [cyrne1-7208](https://github.com/cyrne1-7208/halo/tree/88675bd7) | 4.50x | 3.39x | 3.91x |
| [Scallion3008](https://github.com/Scallion3008/halo/tree/c006396d) | 3.82x | 3.92x | 3.82x |
| [ilyas-mallah](https://github.com/ilyas-mallah/halo/tree/76313908) | 3.98x | 3.36x | 3.65x |
| [pavanmanishd](https://github.com/pavanmanishd/halo/tree/84deb2fc) | 3.69x | 3.39x | 3.54x |
| [narcolepticchicken](https://github.com/narcolepticchicken/halo/tree/d4efa0f8) | 3.11x | 3.87x | 3.47x |
| [JumbikTank](https://github.com/JumbikTank/halo/tree/a43f4cac) | 2.24x | 3.43x | 2.77x |
| [Ashish-Soni08](https://github.com/Ashish-Soni08/halo/tree/9f63a750) | 2.60x | 2.54x | 2.57x |
| [vnicula](https://github.com/vnicula/halo/tree/8a7ec3b5) | 1.98x | 3.22x | 2.52x |
| [ahrazzle](https://github.com/ahrazzle/halo/tree/d77d8385) | 1.76x | 3.16x | 2.35x |
| [Bikz](https://github.com/Bikz/halo/tree/b720f142) | 1.61x | 3.31x | 2.31x |
| [DevMortimer](https://github.com/DevMortimer/halo/tree/5dcdfe69) | 1.89x | 2.71x | 2.26x |
| [Droptops](https://github.com/Droptops/halo/tree/f9040c2e) | 1.45x | 3.02x | 2.09x |
| [Gogo2015](https://github.com/Gogo2015/halo/tree/26142b0b) | 1.14x | 2.50x | 1.69x |
| [phenomenon0](https://github.com/phenomenon0/halo/tree/c77c1528) | 1.00x | 2.65x | 1.63x |
| [uiharu-kazari](https://github.com/uiharu-kazari/halo/tree/34e38507) | 1.02x | 2.49x | 1.58x |
| **This project** | **1.00x** | **1.92x** | **1.39x** |
| [AhmadSaeedZaidi](https://github.com/AhmadSaeedZaidi/halo/tree/7b0ca8e0) | 1.14x | 1.02x | 1.08x |
| [tkharisov7](https://github.com/tkharisov7/halo/tree/ca0e2b4d) | 1.13x | 1.00x | 1.07x |

Speedups not stated by the author are worked out from the rounded rates in the submission file. This project's score joins
two runs: batch 8 from before the batch 1 fix, which does not touch that path, and batch 1 from after it, where the change
is inside the noise and counts as 1.0.

**What the faster entries add**, by their own descriptions:
- **Less recomputation.** Most keep some or all activations in memory. Batch 8 then needs up to 54 GiB, not 31.5 GiB.
- **Recording the step once and replaying it** (CUDA graphs), so the CPU has far less to do. Four of the top five do this.
- **Custom GPU kernels and a faster optimizer step.**

These were outside this project's scope. The first two match the limits our profiles show.

**Where we agree.** Nearly all of them pack the batch. Scallion3008 also keeps SDPA at batch 1, and so does
[joshuaswarren](https://github.com/joshuaswarren/halo/tree/237a5626), whose packing with a batch 1 exception is the
closest design to this one: 1.75x at batch 8 and 1.00x at batch 1, on an RTX 6000 PRO.

**Room in our own packing.** uiharu-kazari describes only running the model on real tokens, and reports 2.49x at batch 8
against our 1.92x. I have not looked into why.
