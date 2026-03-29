# Designator-Guided (DG) Attention

**Depth-Scheduled Differential Payloads for Language Modeling**

David Gao — Purdue University

## Overview

DG Attention replaces raw value projections with *differential payloads* — representations encoding the change between adjacent tokens rather than absolute content. A deterministic depth schedule interpolates from raw content (shallow layers) to pure prev-token differential (deep layers), with no learned parameters.

### Key Results

- **1.4% BPB improvement** over standard attention (1.800 vs 1.826) on FineWeb-10B at 16MB scale
- **Sustained advantage** — improvement grows through 5000 training steps with no plateau
- **Depth schedule is necessary** — constant-α variants underperform standard attention
- **Mechanistic evidence** — standard attention develops depth-varying inter-token redundancy; DG consumes it entirely

### Variance Ratio Finding

Standard attention training creates a redundancy gradient across depth (r₀=1.34 → r₁₀=0.94). DG training produces a flat residual (r≈0.91), confirming the depth schedule exploits real structure in the representation space.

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
- [x] Long-run trajectory (5000 steps, sustained advantage)
- [ ] Scale experiments (16L, 768d — in progress)
- [ ] H100 validation (large batch, competitive BPB)
- [ ] U-shaped schedule (v5 hypothesis)
- [ ] arXiv submission
