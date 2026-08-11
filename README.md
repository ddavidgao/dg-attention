# Designator-Guided (DG) Attention

**Depth-Scheduled Differential Payloads for Language Modeling**

David Gao — Purdue University

## Overview

DG Attention replaces raw value projections with *differential payloads* — representations encoding the change between adjacent tokens rather than absolute content. A deterministic depth schedule interpolates from raw content (shallow layers) to pure prev-token differential (deep layers), with no learned parameters.

### Key Results

- **Matched H100 near-parity** with standard attention at 16MB scale: standard `1.1516` vs DG `1.1554` final quantized BPB
- **5080 control completed but final metric is under audit** — pre-final validation is tied/slightly standard-favored (`1.3028` standard vs `1.3039` DG); final rdquant roundtrip favors DG (`1.3278` standard vs `1.2821` DG), but this is not a clean quantization delta because the final eval uses sliding windows and the runs used different wallclock LR schedules
- **Depth schedule is necessary** — constant-α variants underperform standard attention
- **Mechanistic evidence** — DG changes the value-stream geometry and redundancy profile, but current evidence does not prove a modeling-quality advantage

### Variance Ratio Finding

Standard attention training creates depth-varying adjacent-token structure in value projections. DG changes this profile, but the direction depends on setup and training length. Treat variance ratio as a diagnostic, not as proof that differential payloads improve loss.

## Repository Structure

```
paper/           LaTeX source and compiled PDF
experiments/     Results tables and findings
scripts/         Training, measurement, and ablation scripts
checkpoints/     Model checkpoints (gitignored)
logs/            Training logs (gitignored)
```

## Building the Paper

```bash
cd paper
pdflatex dg_attention.tex
bibtex dg_attention
pdflatex dg_attention.tex
pdflatex dg_attention.tex
```

Or use the build script:

```bash
./paper/build.sh
```

## Related

- [Parameter Golf competition entry](https://github.com/ddavidgao/parameter-golf)
- [OpenAI Parameter Golf](https://github.com/openai/parameter-golf)

## Status

- [x] Core mechanism (v1–v4 design trajectory)
- [x] Variance ratio measurement (matched controls)
- [x] Constant-α ablation (depth schedule necessity)
- [x] Matched 5000-step standard control
- [x] H100 validation (large batch, near-parity negative result)
- [ ] Quantization robustness replication across seeds/bit-depths
- [ ] Capacity reinvestment under fixed 16MB artifact budget
- [ ] U-shaped schedule (v5 hypothesis)
- [ ] arXiv submission
