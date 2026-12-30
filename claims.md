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
