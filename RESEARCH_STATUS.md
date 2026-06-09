# Research Status

## What the previous experiments established

1. The 3D CVAE can reconstruct normalized HVI physical fields well when the
   ground-truth field is passed through the encoder.
2. Under a fair comparison setup, CVAE beats POD+FFX across all validation and
   structured hold-out test splits.
3. The hardest region in the original reconstruction-style evaluation is the
   thin-plate side, especially `thickness=1.5`.

Representative reconstruction-style Relative L2:

| Split | CVAE | POD+FFX |
|---|---:|---:|
| val | 6.42% | 21.75% |
| test_angle | 6.23% | 20.16% |
| test_thickness | 10.73% | 19.32% |
| test_both | 10.94% | 19.17% |

## What the latest condition-only evaluation found

The new script `evaluate_condition_only.py` separates three protocols:

- `reconstruction_upper_bound`: encode the true field, then decode.
- `prior_mean_prediction`: decode with `z=0` and the condition only.
- `prior_sample_mean`: sample `z ~ N(0,I)` 16 times and average predictions.

Latest Relative L2:

| Split | Reconstruction upper bound | Prior z=0 | Prior sample mean |
|---|---:|---:|---:|
| val | 6.42% | 39.38% | 37.23% |
| test_angle | 6.23% | 35.26% | 33.26% |
| test_thickness | 10.73% | 32.56% | 30.99% |
| test_both | 10.94% | 28.67% | 26.67% |

Interpretation: the current CVAE learns a useful latent representation and
decoder, but the standard normal prior used at inference time is too weak for
strict condition-only prediction.

## Recommended next optimization

Implement a Conditional Prior CVAE:

```text
condition c = (thickness, angle)
prior network: c -> mu_prior(c), logvar_prior(c)
sample: z ~ N(mu_prior(c), sigma_prior(c))
decoder: z, c -> predicted 3D field
```

Training should replace the current KL target `N(0,I)` with
`p(z|c) = N(mu_prior(c), sigma_prior(c))`. This directly addresses the gap
between encoder-side reconstruction and condition-only inference.

## Files to use for the next group meeting

- `outputs/condition_only/group_meeting_condition_only_summary.md`
- `outputs/condition_only/fig_split_rel_l2_comparison.png`
- `outputs/condition_only/fig_condition_only_by_thickness.png`
- `汇报材料_POD_FFX_vs_CVAE/汇报说明_POD_FFX与CVAE对比.md`
