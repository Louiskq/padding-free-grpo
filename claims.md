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
