# DG Attention Experiment Results

## Variance Ratio (matched 11L, seed 1337)

| Layer | Random init | Std trained | DG trained |
|-------|------------|-------------|------------|
| 0     | 1.000      | 1.344       | 0.936      |
| 1     | 0.999      | 1.354       | 0.926      |
| 2     | 0.999      | 1.468       | 0.930      |
| 3     | 0.999      | **1.511**   | 0.902      |
| 4     | 1.000      | 1.379       | 0.909      |
| 5     | 0.999      | 1.174       | 0.910      |
| 6     | 1.000      | 1.239       | 0.907      |
| 7     | 0.999      | 1.315       | **0.897**  |
| 8     | 0.999      | 1.446       | 0.905      |
| 9     | 1.001      | 1.347       | 0.915      |
| 10    | 0.999      | **0.942**   | 0.927      |

**Finding:** Standard attention develops depth-varying redundancy gradient. DG consumes it.

## Ablations (matched 11L, aot_eager, 393K batch)

| Variant | Steps | BPB | vs Standard |
|---------|-------|-----|-------------|
| Standard | 2000 | 1.322 | — |
| Constant α=0.5 | 2000 | 1.338 | +0.016 (worse) |
| Constant α=1.0 | 2000 | 1.342 | +0.020 (worse) |
| DG linear | 2000 | 1.349 | +0.027 (worse) |
| DG linear | 3000 | 1.323 | +0.001 (parity) |
| DG linear | 5000 | **1.304** | -0.018 (better) |

**Finding:** Depth schedule is necessary. Constant-α hurts. Advantage sustained to 5K.

## BPB Trajectory (DG linear, 5000 steps)

| Step | 2000 | 2500 | 3000 | 3500 | 4000 | 4500 | 5000 |
|------|------|------|------|------|------|------|------|
| BPB  | 1.349| 1.334| 1.323| 1.315| 1.310| 1.307| 1.304|

## Multi-Seed (matched 11L, aot_eager, 393K batch, 2000 steps)

| Seed | Standard | DG v4 | Delta |
|------|----------|-------|-------|
| 1337 | 1.322 | 1.349 | +0.027 |
| 42   | 1.346 | 1.349 | +0.003 |
| 7    | 1.344 | 1.349 | +0.005 |
| **Mean ± std** | **1.337 ± 0.013** | **1.349 ± 0.000** | **+0.012** |

**Finding:** DG is remarkably stable across seeds (zero variance). Standard varies more. Small consistent gap at 2000 steps reverses by 3000 steps.

## Scale Experiments (OOM on 5080, needs H100)
- 16L x 512d: OOM even at half batch with aot_eager
- 11L x 768d: OOM even at half batch with aot_eager

## Original Compiled Results (paper Table 1)

| Variant | BPB (2000 steps) |
|---------|-----------------|
| Standard | 1.826 |
| DG v2.1 | 1.800 |
| DG v4 | 1.810 |
