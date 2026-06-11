# Condition-aware latent regressor

## 核心结论

本轮实验不重训 3D CVAE，而是复用已有 encoder/decoder：先用 encoder 将训练集物理场编码为 latent mean，再训练轻量回归器学习 `(thickness, angle) -> z`，最后用 decoder 做 condition-only prediction。

验证集选择的最佳回归器是 `kernel_ridge_rbf`。

## Candidate validation

| regressor | val Rel L2 | val Effstr | val density |
|---|---:|---:|---:|
| kernel_ridge_rbf | 10.25% | 13.43% | 5.84% |
| knn4_distance | 10.55% | 13.78% | 6.10% |
| knn8_distance | 10.90% | 14.30% | 6.22% |
| knn16_distance | 11.59% | 14.99% | 6.97% |
| poly5_ridge | 13.08% | 16.40% | 8.57% |
| poly3_ridge | 14.07% | 17.51% | 9.56% |
| poly2_ridge | 14.83% | 18.45% | 10.16% |

## Split-level comparison

| split | reconstruction upper bound | prior sample mean | latent regressor |
|---|---:|---:|---:|
| val | 6.42% | 37.23% | 10.25% |
| test_angle | 6.23% | 33.26% | 9.61% |
| test_thickness | 10.73% | 30.99% | 13.55% |
| test_both | 10.94% | 26.67% | 12.66% |

## Thickness focus

| split | thickness | cases | latent Rel L2 | Effstr | density |
|---|---:|---:|---:|---:|---:|
| test_both | 1.5 | 3 | 19.64% | 23.36% | 15.47% |
| test_both | 2.0 | 3 | 7.79% | 10.08% | 4.86% |
| test_both | 2.5 | 3 | 10.56% | 14.48% | 4.77% |
| test_thickness | 1.5 | 28 | 19.82% | 23.69% | 15.48% |
| test_thickness | 2.0 | 28 | 8.26% | 10.89% | 4.79% |
| test_thickness | 2.5 | 28 | 12.57% | 17.62% | 4.93% |

## 组会表述建议

这一步可以表述为：我们针对标准正态 prior 导致 condition-only 误差升高的问题，做了一个无需重训大模型的 condition-aware latent bridge。如果 latent regressor 明显优于 prior sampling，就说明优化方向成立；下一步可把这个后处理桥接升级为端到端 Conditional Prior CVAE。
