# Skill: Adapt ODE-Diff to Our COVID Trajectory Benchmark

## 0. Purpose

Modify the ODE-Diff COVID repository so that it can run as a faithful trajectory-level baseline on our generated COVID benchmark.

This skill intentionally follows **Scheme A**, not Scheme B:

- Keep ODE-Diff as a trajectory-level conditional diffusion model.
- Do **not** rewrite it into a scalar causal inference model.
- Adapt our data generator and repository interface so ODE-Diff receives the type of trajectory files it expects.

The final terminal value of each generated trajectory can still be used for scalar causal metrics such as PEHE and ATE error, but the ODE-Diff model itself should remain trajectory-based.

---

## 1. Key corrections to keep in mind

Several points are easy to implement incorrectly.

### Correction 1: `gt_dataset` must not be the true counterfactual trajectory

In the original ODE-Diff sampling code, `gt` is used inside expert guidance as the **observed factual reference trajectory**. It is used together with `expf` and `expc` to form guidance losses. Therefore, for our benchmark:

```text
gt_dataset = factual observed trajectory of the same sample
```

Do **not** set:

```text
gt_dataset = true counterfactual trajectory
```

That would leak counterfactual ground truth into sampling.

The true counterfactual trajectory should be stored only for offline evaluation.

---

### Correction 2: training condition and sampling condition should be separated

The original code uses two dataloaders:

```text
test_dataset   -> used as conditional input during training
sample_dataset -> used as conditional input during sampling
```

For our benchmark, these should generally be different:

```text
test_dataset   = hybrid prior under the factual policy
sample_dataset = hybrid prior under the counterfactual / target policy
```

Do **not** use the same factual hybrid trajectory for both training and counterfactual sampling unless you explicitly want to test factual reconstruction only.

---

### Correction 3: `expert_y_c` is allowed, but it must be imperfect

ODE-Diff uses expert counterfactual trajectories during sampling guidance. This is part of the method. However, the expert trajectories must come from an **imperfect expert ODE**, not from the ground-truth simulator with the same parameters.

Do not use:

```text
expert_y_c = true counterfactual trajectory
```

Use:

```text
expert_y_c = counterfactual trajectory from simplified / misspecified expert ODE
```

---

### Correction 4: normalize all guidance and condition files with the same target scaler

The repository has inconsistent dataset behavior:

- `CustomDatasetTrain` fits a `MinMaxScaler` and transforms training target data.
- `CustomDataset` does not necessarily fit and apply the same scaler to auxiliary files in the same way.

Therefore, for this adaptation, use the following safe rule:

```text
train target file: raw scale
all condition / factual-reference / expert files: normalized to [0, 1] using the train target scaler
```

Then keep `neg_one_to_one: True` so the code maps normalized values into `[-1, 1]`.

This keeps training targets, conditions, expert trajectories, and guidance references in the same scale.

---

### Correction 5: fix the weight-shape bug

In `gaussian_diffusion.py`, the original code does:

```python
weight = weight.squeeze(-1)
train_loss = train_loss * weight
```

If `weight` has shape `[B, 1, 1]`, this becomes `[B, 1]`, and multiplying by `train_loss` of shape `[B]` can broadcast incorrectly to `[B, B]`.

Replace it with:

```python
weight = weight.reshape(weight.shape[0])
train_loss = train_loss * weight
```

---

### Correction 6: do not keep hard-coded sampling constants

The original COVID code hard-codes values such as:

```python
size_every = 121
shape = [52, 1]
for aa in range(100):
```

For our benchmark, these must become config-driven:

```python
seq_length = config["model"]["params"]["seq_length"]
feature_size = config["model"]["params"]["feature_size"]
sample_size = config["dataloader"]["sample_size"]
num_sample_repeats = config["dataloader"].get("num_sample_repeats", 100)
```

---

## 2. Target benchmark definition

Use the following benchmark setting:

```text
history window: 14 days
prediction horizon: 30 days
outcome trajectory: cumulative future death increment
treatment: strict vs relaxed policy arm
ground-truth simulator: current 10-state COVID ODE
expert ODE: simplified or misspecified ODE
training target: factual future death trajectory
sampling target: counterfactual future death trajectory
evaluation target: true counterfactual future death trajectory
```

Outcome definition:

```text
Y_t = D(anchor + t) - D(anchor),  t = 1, ..., H
```

where:

```python
H = CAUSAL_FUTURE_DAYS  # currently 30
```

Use cumulative future death increment rather than daily death increment. It is smoother, non-negative, and its final value matches the existing scalar terminal outcome.

---

## 3. Required dataset files

Create a new dataset directory:

```text
covid-19/Data/datasets/our_covid/
```

It should contain these files:

```text
train_y_factual_raw.csv
cond_hybrid_train_norm.csv
cond_hybrid_sample_norm.csv
gt_y_factual_norm.csv
expert_y_f_norm.csv
expert_y_c_norm.csv
weights.csv
true_y_counterfactual_raw.csv
true_y_counterfactual_norm.csv
metadata.csv
scaler_stats.json
```

### 3.1 File roles

| File | Used by ODE-Diff? | Role |
|---|---:|---|
| `train_y_factual_raw.csv` | yes | factual outcome trajectory used as diffusion training target |
| `cond_hybrid_train_norm.csv` | yes | factual-policy hybrid prior used as training condition |
| `cond_hybrid_sample_norm.csv` | yes | counterfactual-policy hybrid prior used as sampling condition |
| `gt_y_factual_norm.csv` | yes | factual observed trajectory used as reference in expert guidance |
| `expert_y_f_norm.csv` | yes | imperfect expert ODE factual trajectory |
| `expert_y_c_norm.csv` | yes | imperfect expert ODE counterfactual trajectory |
| `weights.csv` | yes | per-sample training weight |
| `true_y_counterfactual_raw.csv` | no | offline evaluation only |
| `true_y_counterfactual_norm.csv` | no | offline debugging / optional evaluation |
| `metadata.csv` | no | sample-level metadata for evaluation and debugging |
| `scaler_stats.json` | no | records min/max used to normalize auxiliary files |

### 3.2 CSV layout

For trajectory files, use one column and write each sample as `H` consecutive rows:

```text
value
sample_0_day_1
sample_0_day_2
...
sample_0_day_30
sample_1_day_1
sample_1_day_2
...
sample_1_day_30
```

For `N` samples and `H=30`, each trajectory CSV should have:

```text
N * 30 rows
1 value column
```

`weights.csv` should have one row per sample:

```text
value
1.0
1.0
...
```

`metadata.csv` should have one row per sample:

```text
sample_id
anchor_city_id
anchor_time
a_factual
a_counterfactual
population
y_factual_terminal
y_counterfactual_terminal
ite_terminal
```

---

## 4. Modify `simulate_daily_data_train.py`

Keep the current scalar dataset output. Add a new export path for ODE-Diff trajectory files.

### 4.1 Add trajectory recording

When generating factual and counterfactual future trajectories, currently the code integrates over a daily grid. Store all future daily states, not only the terminal value.

For each sample:

```python
D_anchor = y_anchor[9].item()

Y_factual_traj = [
    y_factual_states[t, 9].item() - D_anchor
    for t in range(1, H + 1)
]

Y_counterfactual_traj = [
    y_counterfactual_states[t, 9].item() - D_anchor
    for t in range(1, H + 1)
]
```

### 4.2 Export factual and true counterfactual

Write:

```text
train_y_factual_raw.csv
true_y_counterfactual_raw.csv
```

### 4.3 Export imperfect expert trajectories

Create an imperfect expert ODE. First implementation recommendation:

```text
same 10-state ODE structure, but:
- fixed strict beta and relaxed beta
- no pressure-dependent beta
- global coarse alpha and delta
- no sample-specific expert fitting
```

Generate:

```text
expert_y_f_raw
expert_y_c_raw
```

Then normalize them using the train target scaler and write:

```text
expert_y_f_norm.csv
expert_y_c_norm.csv
```

Do not use the ground-truth simulator with identical parameters for expert trajectories.

### 4.4 Export hybrid prior trajectories

Preferred version:

```text
cond_hybrid_train = output of deterministic prior under factual policy
cond_hybrid_sample = output of deterministic prior under counterfactual policy
```

Minimal acceptable version:

```text
cond_hybrid_train = imperfect expert factual trajectory
cond_hybrid_sample = imperfect expert counterfactual trajectory
```

This is acceptable for a first baseline because it preserves a trajectory-level prior condition, but document it clearly.

Write:

```text
cond_hybrid_train_norm.csv
cond_hybrid_sample_norm.csv
```

### 4.5 Export factual guidance reference

Write:

```text
gt_y_factual_norm.csv
```

This should be the factual observed trajectory normalized with the same scaler as the training target.

Again: do not use true counterfactual here.

### 4.6 Export weights

First version:

```python
weight = 1.0
```

This is acceptable because the current treatment assignment is approximately randomized.

Optional version:

```python
if a_factual == 1:
    weight = 1.0 / CAUSAL_TREATMENT_ONE_PROB
else:
    weight = 1.0 / (1.0 - CAUSAL_TREATMENT_ONE_PROB)
```

---

## 5. Shared normalization procedure

Fit the scaler only on factual training trajectories:

```python
train_min = train_y_factual_raw.min()
train_max = train_y_factual_raw.max()
```

Normalize every auxiliary trajectory using:

```python
y_norm = (y_raw - train_min) / (train_max - train_min + 1e-8)
y_norm = np.clip(y_norm, 0.0, 1.0)
```

Write `scaler_stats.json`:

```json
{
  "train_min": 0.0,
  "train_max": 1.0,
  "horizon": 30,
  "note": "Auxiliary files are normalized with the train factual trajectory scaler."
}
```

Keep `train_y_factual_raw.csv` raw because `CustomDatasetTrain` will fit and transform it internally.

Keep all auxiliary files normalized to `[0, 1]` because `CustomDataset` will map them to `[-1, 1]` when `neg_one_to_one: True`.

---

## 6. Add a data sanity-check script

Create:

```text
covid-19/check_our_covid_data.py
```

It should verify:

```text
all required files exist
trajectory CSV rows = N * H
weights rows = N
metadata rows = N
no NaN
no inf
all normalized files are within [0, 1], or close after numerical tolerance
terminal factual trajectory matches metadata y_factual_terminal
terminal counterfactual trajectory matches metadata y_counterfactual_terminal
```

Also print:

```text
N samples
H horizon
train target min/max
expert factual min/max
expert counterfactual min/max
mean terminal ITE
```

---

## 7. Add a new ODE-Diff config

Create:

```text
covid-19/Config/our_covid_Ours.yaml
```

Base it on the original `data1_Ours.yaml`, but modify the following.

### 7.1 Model shape

```yaml
model:
  target: Models.interpretable_diffusion.gaussian_diffusion.Diffusion_TS
  params:
    seq_length: 30
    feature_size: 1
    n_layer_enc: 2
    n_layer_dec: 2
    d_model: 64
    timesteps: 500
    sampling_timesteps: 500
    loss_type: 'l1'
    beta_schedule: 'cosine'
    n_heads: 4
    mlp_hidden_times: 4
    attn_pd: 0.01
    resid_pd: 0.01
    kernel_size: 1
    padding_size: 0
```

### 7.2 Dataset paths

```yaml
dataloader:
  train_dataset:
    target: Utils.Data_utils.real_datasets.CustomDatasetTrain
    params:
      name: our_covid_train_y
      proportion: 1.0
      data_root: ./Data/datasets/our_covid/train_y_factual_raw.csv
      window: 30
      save2npy: True
      neg_one_to_one: True
      seed: 123
      period: train

  test_dataset:
    target: Utils.Data_utils.real_datasets.CustomDataset
    params:
      name: our_covid_cond_train
      proportion: 1.0
      data_root: ./Data/datasets/our_covid/cond_hybrid_train_norm.csv
      window: 30
      save2npy: True
      neg_one_to_one: True
      seed: 123
      period: train

  sample_dataset:
    target: Utils.Data_utils.real_datasets.CustomDataset
    params:
      name: our_covid_cond_sample
      proportion: 1.0
      data_root: ./Data/datasets/our_covid/cond_hybrid_sample_norm.csv
      window: 30
      save2npy: True
      neg_one_to_one: True
      seed: 123
      period: train

  gt_dataset:
    target: Utils.Data_utils.real_datasets.CustomDataset
    params:
      name: our_covid_gt_factual
      proportion: 1.0
      data_root: ./Data/datasets/our_covid/gt_y_factual_norm.csv
      window: 30
      save2npy: True
      neg_one_to_one: True
      seed: 123
      period: train

  expf_dataset:
    target: Utils.Data_utils.real_datasets.CustomDataset
    params:
      name: our_covid_expert_f
      proportion: 1.0
      data_root: ./Data/datasets/our_covid/expert_y_f_norm.csv
      window: 30
      save2npy: True
      neg_one_to_one: True
      seed: 123
      period: train

  expc_dataset:
    target: Utils.Data_utils.real_datasets.CustomDataset
    params:
      name: our_covid_expert_c
      proportion: 1.0
      data_root: ./Data/datasets/our_covid/expert_y_c_norm.csv
      window: 30
      save2npy: True
      neg_one_to_one: True
      seed: 123
      period: train

  weight_dataset:
    target: Utils.Data_utils.real_datasets.CustomDataset
    params:
      name: our_covid_weights
      proportion: 1.0
      data_root: ./Data/datasets/our_covid/weights.csv
      window: 1
      save2npy: True
      neg_one_to_one: False
      seed: 123
      period: train

  batch_size: 32
  sample_size: 32
  num_sample_repeats: 100
  shuffle: False
```

---

## 8. Modify `covid-19/main.py`

### 8.1 Replace hard-coded shape and sample size

Find the sampling path that calls:

```python
trainer.sample(..., size_every=121, ..., shape=[52, 1])
```

Replace it with:

```python
seq_length = config["model"]["params"]["seq_length"]
feature_size = config["model"]["params"]["feature_size"]
sample_size = config["dataloader"].get("sample_size", len(dataset))
num_sample_repeats = config["dataloader"].get("num_sample_repeats", 100)

samples = trainer.sample(
    num=len(dataset),
    size_every=sample_size,
    dataloader_a=dataloader,
    dataloader_gt=gt_dataloader,
    dataloader_expf=expf_dataloader,
    dataloader_expc=expc_dataloader,
    w_v=args.w_v,
    w_d=args.w_d,
    shape=[seq_length, feature_size],
    num_sample_repeats=num_sample_repeats,
)
```

This requires modifying `Trainer.sample` to accept `num_sample_repeats`.

---

## 9. Modify `covid-19/engine/solver.py`

### 9.1 Add `num_sample_repeats`

Change:

```python
def sample(self, num, size_every, dataloader_a, dataloader_gt, dataloader_expf, dataloader_expc, w_v, w_d, shape=None):
```

to:

```python
def sample(
    self,
    num,
    size_every,
    dataloader_a,
    dataloader_gt,
    dataloader_expf,
    dataloader_expc,
    w_v,
    w_d,
    shape=None,
    num_sample_repeats=100,
):
```

Replace:

```python
for aa in range(100):
```

with:

```python
for aa in range(num_sample_repeats):
```

### 9.2 Avoid generating the wrong batch size for the last batch

The original code always passes:

```python
batch_size=size_every
```

This can be wrong for the last batch if it is smaller than `size_every`.

Replace:

```python
sample = self.ema.ema_model.generate_mts(
    a=x_a,
    gt=x_gt,
    expf=x_expf,
    expc=x_expc,
    w_v=w_v,
    w_d=w_d,
    batch_size=size_every,
)
```

with:

```python
current_batch_size = x_a.shape[0]

sample = self.ema.ema_model.generate_mts(
    a=x_a,
    gt=x_gt,
    expf=x_expf,
    expc=x_expc,
    w_v=w_v,
    w_d=w_d,
    batch_size=current_batch_size,
)
```

### 9.3 Preserve repeat structure for evaluation

Current implementation row-stacks all repeated samples. That is acceptable, but the evaluation script must reshape:

```python
samples = samples.reshape(num_sample_repeats, N, H, 1)
```

If you prefer cleaner output, save the repeat dimension explicitly in `solver.py`.

---

## 10. Modify `covid-19/Models/interpretable_diffusion/gaussian_diffusion.py`

### 10.1 Fix training weight shape

In `_train_loss`, replace:

```python
weight = weight.squeeze(-1)
train_loss = reduce(train_loss, 'b ... -> b (...)', 'mean')
train_loss = train_loss * extract(self.loss_weight, t, train_loss.shape)
train_loss = train_loss * weight
```

with:

```python
train_loss = reduce(train_loss, 'b ... -> b (...)', 'mean')
train_loss = train_loss * extract(self.loss_weight, t, train_loss.shape)

weight = weight.reshape(weight.shape[0]).to(train_loss.device)
train_loss = train_loss * weight
```

Add an assertion:

```python
assert weight.shape == train_loss.shape, f"weight shape {weight.shape} != train_loss shape {train_loss.shape}"
```

### 10.2 Optional: guard expert alignment

If `align_expert_by_peak_shift_after_t_numpy` becomes unstable for short 30-day trajectories, add a config flag to disable alignment or use identity alignment. First try without changing it.

---

## 11. Add evaluation script

Create:

```text
covid-19/evaluate_our_covid.py
```

Inputs:

```text
--sample_path OUTPUT/our-covid-ode-diff/ddpm_fake_*.npy
--true_cf_path Data/datasets/our_covid/true_y_counterfactual_raw.csv
--factual_path Data/datasets/our_covid/train_y_factual_raw.csv
--metadata_path Data/datasets/our_covid/metadata.csv
--num_sample_repeats 100
--horizon 30
```

### 11.1 Load samples

The generated samples are saved after inverse transformation by `main.py`, so they should be in raw target scale.

If shape is:

```text
[num_sample_repeats * N, H, 1]
```

reshape to:

```python
samples = samples.reshape(num_sample_repeats, N, H, 1)
```

Compute mean prediction:

```python
pred_cf_mean = samples.mean(axis=0)
```

### 11.2 Load true counterfactual

Load `true_y_counterfactual_raw.csv` and reshape:

```python
true_cf = values.reshape(N, H, 1)
```

### 11.3 Metrics

Compute trajectory-level metrics:

```text
trajectory RMSE
trajectory MAE
trajectory Pearson correlation
Wasserstein distance if scipy is available
prediction interval coverage at 75%, 90%, 95%
```

Compute terminal metrics:

```python
pred_terminal = pred_cf_mean[:, -1, 0]
true_terminal = true_cf[:, -1, 0]
```

Report:

```text
terminal counterfactual RMSE
terminal counterfactual MAE
terminal ATE error
terminal PEHE
```

For PEHE, use metadata:

```python
true_ite = metadata["ite_terminal"]
```

Predicted ITE depends on factual treatment:

```python
if a_factual == 0:
    pred_ite = pred_cf_terminal - y_factual_terminal
else:
    pred_ite = y_factual_terminal - pred_cf_terminal
```

Then:

```python
PEHE = sqrt(mean((pred_ite - true_ite)^2))
ATE error = abs(mean(pred_ite) - mean(true_ite))
```

---

## 12. Add run commands

Training:

```bash
cd covid-19

python main.py \
  --name our-covid-ode-diff \
  --config_file ./Config/our_covid_Ours.yaml \
  --gpu 0 \
  --train
```

Sampling without expert guidance:

```bash
python main.py \
  --name our-covid-ode-diff \
  --config_file ./Config/our_covid_Ours.yaml \
  --gpu 0 \
  --sample 0 \
  --milestone <MILESTONE> \
  --w_d 0 \
  --w_v 0
```

Sampling with expert guidance:

```bash
python main.py \
  --name our-covid-ode-diff \
  --config_file ./Config/our_covid_Ours.yaml \
  --gpu 0 \
  --sample 0 \
  --milestone <MILESTONE> \
  --w_d 0.1 \
  --w_v 0.1
```

Evaluation:

```bash
python evaluate_our_covid.py \
  --sample_path OUTPUT/our-covid-ode-diff/ddpm_fake_our-covid-ode-diff_<SEED>_cdir_<WV>_<WD>.npy \
  --true_cf_path Data/datasets/our_covid/true_y_counterfactual_raw.csv \
  --factual_path Data/datasets/our_covid/train_y_factual_raw.csv \
  --metadata_path Data/datasets/our_covid/metadata.csv \
  --num_sample_repeats 100 \
  --horizon 30
```

---

## 13. Implementation order

Follow this order.

### Step 1: Data export

Modify `simulate_daily_data_train.py` to export all required trajectory files.

Do not touch ODE-Diff model code yet.

### Step 2: Data sanity check

Run:

```bash
python check_our_covid_data.py
```

Fix all data shape, NaN, normalization, and terminal-value mismatches before training.

### Step 3: Config adaptation

Create:

```text
Config/our_covid_Ours.yaml
```

### Step 4: Main and solver fixes

Modify:

```text
main.py
engine/solver.py
```

Make sampling shape, sample size, and number of repeats config-driven.

### Step 5: Weight-shape fix

Modify:

```text
Models/interpretable_diffusion/gaussian_diffusion.py
```

Fix the weight reshape issue.

### Step 6: No-guidance debug run

Run sampling with:

```bash
--w_d 0 --w_v 0
```

Verify output shape:

```text
[num_sample_repeats * N, 30, 1]
```

### Step 7: Expert-guided run

Run small guidance sweeps:

```text
w_d, w_v in {0.0, 0.1, 0.5, 1.0}
```

### Step 8: Evaluation

Run:

```bash
python evaluate_our_covid.py ...
```

Report both trajectory-level metrics and terminal causal metrics.

---

## 14. Reasonable vs unreasonable modifications

### Reasonable modifications

```text
Changing seq_length from 52 to 30
Changing dataset paths
Adding our trajectory exporter
Adding imperfect expert ODE trajectory export
Adding separate factual-condition and counterfactual-condition files
Making sampling shape and sample size config-driven
Making number of sample repeats config-driven
Fixing training weight shape
Adding shared normalization / pre-normalized auxiliary files
Adding evaluation scripts
```

These preserve ODE-Diff's trajectory-level diffusion objective.

### Unreasonable modifications

```text
Changing ODE-Diff into scalar diffusion
Training on true counterfactual outcomes
Passing true counterfactual trajectory as gt_dataset
Using true counterfactual trajectory as expert_y_c
Using the exact same simulator and exact same parameters for expert ODE and ground truth
Using factual hybrid condition for counterfactual sampling without justification
Normalizing every CSV independently
Leaving shape=[52,1] or size_every=121 hard-coded
```

---

## 15. Paper wording after adaptation

Use:

```text
Since ODE-Diff is originally designed for trajectory-level counterfactual generation, we evaluate it under its faithful setting by converting our COVID simulator outputs into future death trajectories. Each sample contains a 30-day cumulative death-increment trajectory under the factual policy and the corresponding counterfactual trajectory for offline evaluation. The diffusion model is conditioned on a deterministic trajectory prior, and expert factual/counterfactual trajectories are generated by an imperfect simplified ODE, following the original ODE-Diff design.
```

Do not write:

```text
We directly apply ODE-Diff to our scalar outcome dataset.
```

Use:

```text
We adapt the data interface of ODE-Diff to our generated COVID benchmark while preserving its trajectory-level diffusion and expert-guidance mechanism.
```

---

## 16. Final expected behavior

After modification, the repository should support:

```text
Input:
  our generated COVID trajectory benchmark

Training:
  ODE-Diff learns factual future death trajectories

Sampling:
  ODE-Diff generates counterfactual future death trajectories under the target policy condition

Guidance:
  factual reference = observed factual trajectory
  expert factual = imperfect expert factual trajectory
  expert counterfactual = imperfect expert counterfactual trajectory

Evaluation:
  trajectory RMSE / MAE / correlation / Wasserstein / interval coverage
  terminal counterfactual RMSE
  terminal PEHE
  terminal ATE error
```

This gives a faithful ODE-Diff baseline while still allowing terminal-outcome comparison with our own method.
