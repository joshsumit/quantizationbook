# Code-pass notes: editor e12 (Chapters 23–24)

| File | Status | Runtime |
|---|---|---:|
| `code/ch23/moe_calibration_coverage.py` | runs; assertions pass | 0.2 s |
| `code/ch24/eval_significance.py` | runs; assertions pass | 0.9 s |
| `code/ch24/logit_agreement.py` | runs; assertions pass | 2.4 s |

## Book text changes needed

None. The `logit_agreement.py` demo no longer prints per-domain values from
synthetic token ranges that produced indistinguishable KL scores. The
`per_domain_agreement` helper remains available for real domain-specific
prompt sets.
