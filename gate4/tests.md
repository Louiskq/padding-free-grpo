# Gate 4 test results

Version B is `f3ee15f09934c40525c023910a84f8dbe61468c7`, version C is `ba8b504f92c82d7777fc76df3137c7124a9c66e8`.
Everything here ran on a CPU, so none of it shows FlashAttention 3 keeping answers apart on the GPU.

| Check | Result | Logs |
|---|---|---|
| New tests and the row-position tests, on B and C | all pass | `g4-fixed-b`, `g4-fixed-c` |
| Positions that do not restart at 0 | caught: 5 tests fail | `g4-break-on-purpose` |
| Scores shifted by one token | caught: 5 tests fail | `g4-break-on-purpose` |
| Packing never switched on | caught: 2 tests fail | `g4-break-on-purpose` |
| Halo's GRPO tests, on C | all pass | `g4-suite-c-0` to `-9` |
| Halo's conventions, config, data and trainers tests, on C | 37 failures and 8 errors | `g4-suite-c-0` to `-9` |

**Those 45 are not from this change.** The same ones fail on Halo's original code (`g4-base-check-1` to `-4`), except
`test_routing_pinned_on_its_own_picks_changes_nothing[gpt_oss]`, which passed there once. Repeated, it fails 5 out of 5
times on both versions (`g4-flaky-base`, `g4-flaky-c`).

**What went wrong on the way**
- My first tests compared losses too close to zero to mean anything. Their own guard failed them, and I changed the
  objective, not the guard.
- The safety check read the GPU count first, which broke two of Halo's tests. It now reads the attention type first.
- The container reserved the ports Halo's multi-process tests need, so 293 tests stopped before they began. Setting
  `net.ipv4.ip_local_port_range` to the range they ask for fixed it.

Packed and padded scores agree within 1e-4 relative or 1e-5 absolute, and gradients within 1e-3 relative or 1e-5
absolute, in fp32 on a tiny Qwen3.
