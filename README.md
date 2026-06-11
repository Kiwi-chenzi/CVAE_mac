# ROM: CVAE for HVI 3D Physical Field Prediction

This project studies reduced-order / generative modeling for hypervelocity
impact (HVI) 3D physical fields. The main task is to predict normalized
`Effstr` and `density` volumes from the condition parameters:

- `thickness`: 1.0 to 3.0
- `angle`: 0 to 30

The current codebase contains:

- A 3D conditional VAE (CVAE) training and evaluation pipeline.
- A fair POD+FFX baseline evaluation under the same 64^3 normalized setting.
- A condition-only CVAE evaluation that separates reconstruction from true
  parameter-only prediction.

## Current Status

The original CVAE reconstruction-style evaluation is strong: Relative L2 is
about 6% to 11% across validation and structured hold-out test sets. Under the
fair POD+FFX comparison, CVAE outperforms POD+FFX on all tested splits.

The latest condition-only evaluation shows an important gap: when the model is
asked to predict from only `(thickness, angle)` using the standard normal prior
for `z`, Relative L2 rises to about 27% to 37%. This means the trained decoder
and latent representation are useful, but the inference-time prior is not yet
condition-aware enough for strict fast prediction.

The newest follow-up experiment adds a post-hoc condition-aware latent
regressor. It encodes training cases to latent means, learns
`(thickness, angle) -> z`, and reuses the existing decoder. This reduces
condition-only Relative L2 to about 10% to 14%, which strongly supports the
Conditional Prior CVAE direction.

The next research direction is therefore a Conditional Prior CVAE:

```text
p(z | thickness, angle)
```

so inference can sample or choose a latent code that matches the given physical
condition without encoding the ground-truth field.

## Key Files

- `train.py`: CVAE training.
- `evaluate.py`: reconstruction-style CVAE evaluation.
- `evaluate_pod_ffx.py`: fair POD+FFX baseline evaluation.
- `evaluate_condition_only.py`: condition-only CVAE evaluation.
- `evaluate_latent_regressor.py`: post-hoc condition-aware latent regressor.
- `predict.py`: single-condition prediction utility.
- `configs/default.yaml`: default CVAE training configuration.
- `EXPERIMENT_REPORT.md`: original CVAE experiment report.
- `汇报材料_POD_FFX_vs_CVAE/`: packaged POD+FFX vs CVAE group-meeting materials.
- `outputs/condition_only/`: latest condition-only evaluation tables and figures.
- `outputs/latent_regressor/`: latest condition-aware latent bridge results.

## Data and Large Artifacts

Large local artifacts are intentionally excluded from git:

- `grid_data.h5`
- `particle_data_t04.h5`
- model checkpoints under `outputs/checkpoints/`
- local Python environment under `venv/`

Keep these files locally or in external artifact storage. The repository tracks
source code, configuration, reports, and lightweight result tables/figures.

## Reproduce Latest Condition-only Evaluation

Use the project virtual environment if available:

```bash
./venv/bin/python evaluate_condition_only.py \
  --checkpoint outputs/checkpoints/best_model.pth \
  --num_samples 16 \
  --output_dir outputs/condition_only
```

For a quick smoke test:

```bash
./venv/bin/python evaluate_condition_only.py \
  --splits val test_both \
  --max_cases_per_split 2 \
  --num_samples 4 \
  --output_dir outputs/condition_only_smoke
```

## Latest Group-meeting Story

The current CVAE should be presented as a strong representation/reconstruction
model. Standard prior sampling is not yet enough for strict condition-only
prediction, but a lightweight condition-aware latent regressor already closes
most of the gap. This motivates replacing the post-hoc regressor with an
end-to-end conditional prior network in the next model version.
