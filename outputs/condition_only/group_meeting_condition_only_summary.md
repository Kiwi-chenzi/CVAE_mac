# CVAE condition-only prediction evaluation

## 核心结论

本轮新增评估把 CVAE 的“输入真实场后的重建能力”和“只给 thickness/angle 的真实预测能力”分开统计。`prior_sample_mean` 使用 16 次先验采样的均值作为主结果。

## Split-level Relative L2

| split | reconstruction upper bound | prior z=0 | prior sample mean |
|---|---:|---:|---:|
| val | 6.42% | 39.38% | 37.23% |
| test_angle | 6.23% | 35.26% | 33.26% |
| test_thickness | 10.73% | 32.56% | 30.99% |
| test_both | 10.94% | 28.67% | 26.67% |

## Thickness focus

| split | method | thickness | cases | overall Rel L2 | Effstr Rel L2 | density Rel L2 |
|---|---|---:|---:|---:|---:|---:|
| test_both | prior_sample_mean | 1.5 | 3 | 34.15% | 36.68% | 31.67% |
| test_both | prior_sample_mean | 2.0 | 3 | 22.51% | 26.68% | 17.93% |
| test_both | prior_sample_mean | 2.5 | 3 | 23.34% | 27.01% | 19.55% |
| test_thickness | prior_sample_mean | 1.5 | 28 | 37.28% | 40.13% | 34.48% |
| test_thickness | prior_sample_mean | 2.0 | 28 | 26.87% | 31.03% | 22.52% |
| test_thickness | prior_sample_mean | 2.5 | 28 | 28.80% | 33.23% | 24.30% |

## Uncertainty summary

| split | cases | sample Rel L2 mean | sample Rel L2 std | mean voxel variance |
|---|---:|---:|---:|---:|
| test_angle | 54 | 36.38% | 4.60% | 0.008617 |
| test_both | 9 | 29.83% | 3.73% | 0.007706 |
| test_thickness | 84 | 34.02% | 3.79% | 0.008302 |
| val | 50 | 40.01% | 3.84% | 0.008223 |

## 组会表述建议

当前 checkpoint 的重建上界仍然说明编码器/解码器学到了有效的三维场表示；condition-only 结果则用于判断它是否已经能作为严格的快速预测模型。如果 condition-only 与重建上界差距明显，下一步应学习条件先验 `p(z|thickness, angle)`，让推理阶段不依赖真实物理场编码。
