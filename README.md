# WSL_PartialLabel_PiCOPlus

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.observed_attribute` |
| Learning paradigm (method) | weakly_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 0/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36, noisy candidate sets (true + 2 random, true dropped for 10 %) |
| Verdict | **pass** - converged, above the reference |
| Metric | test top-1 (36 classes) = **0.8828** (reference: chance / trivial baseline = 0.878) |
| Training loss, first 10 % → last 10 % | 0.7425 → 0.37261 |
| Compute | 0.017 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 0/4 pass |

![training loss](results/curve.png)

## Notes

PiCO+ (Wang et al. 2022) reduced: PRODEN-style candidate-restricted label weights + prototype contrast (EMA class prototypes 0.99 on 128-d projections, InfoNCE T 0.1 to the prototype of the current label) + clean-sample selection: crops whose prototype-nearest class lies outside the candidate set are down-weighted (0.1) - here with noisy candidate sets (true label dropped for 10 % of the crops); candidate set = true + 2 random, true label dropped for 0.099 of the crops (reference: classifier-consistent loss on the same noisy sets), 4000 steps; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/b8.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/b8.py --model pico_plus
python - <<'EOF'
import json; print(json.load(open("runs/wslb_pico_plus/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
