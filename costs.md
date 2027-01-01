# Modal costs

Budget: $25 in total. Stop and report at $20.

Rates from `modal billing rates` on 2026-12-30: H200 $4.99/h, CPU $0.0473 per core-hour, memory $0.008 per GiB-hour.
A GPU job asks for 8 cores and 64 GiB, so it costs $5.88/h. A CPU job asks for 4 cores and 16 GiB, $0.32/h.
"Estimate" is container seconds times the rate. "Billed" comes from `modal billing report`, once Modal shows it.

| Date | Job | Container seconds | Estimate | Billed | Running total |
|---|---|---|---|---|---|
| 2026-12-30 | g0-smoke-show (CPU) | 83 | $0.007 | $0.008 | $0.01 |
| 2026-12-30 | g0-base-vs-base (H200) | 1789 | $2.92 | $2.98 | $2.99 |
| 2026-12-31 | g2-count-padding (CPU) | 141 | $0.012 | $0.013 | $3.00 |
| 2026-12-31 | g3-profile-base (H200), stopped halfway: my laptop slept | 165 | $0.27 | $0.28 | $3.28 |
| 2026-12-31 | g3-profile-base-stack (H200) | 155 | $0.25 | $0.25 | $3.53 |
| 2027-01-01 | g4-*: 25 CPU test jobs, on versions A, B and C | 13913 | $1.24 | $1.36 | $4.89 |
| 2027-01-01 | g5-gpu-check (H200) | 209 | $0.34 | $0.34 (estimate) | $5.23 |
| 2027-01-01 | g5-drift (H200) | 215 | $0.35 | $0.35 (estimate) | $5.58 |
| 2027-01-01 | g5-preview-1-a-to-c (H200), stopped by my time limit | 556 | $0.91 | $0.91 (estimate) | $6.49 |
| 2027-01-01 | g5-a-to-c (H200), full comparison | 1683 | $2.75 | $2.75 (estimate) | $9.24 |
| 2027-01-01 | g5-b-to-c (H200), full comparison | 1668 | $2.72 | $2.72 (estimate) | $11.96 |
| 2027-01-01 | g5-profile-c-x8, -a-x1, -c-x1 (H200), two recordings each | 703 | $1.15 | $1.15 (estimate) | $13.11 |
| 2027-01-01 | g5-fix-*: 5 CPU test jobs | 1476 | $0.13 | $0.13 (estimate) | $13.24 |
| 2027-01-01 | g5-a-to-c-x1-fixed (H200) | 744 | $1.21 | $1.21 (estimate) | $14.45 |
| 2027-01-01 | g6-reproduce-clean-clone (H200) | 922 | $1.51 | $1.51 (estimate) | $15.96 |
