# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The reproduced scores justify that milestone: the artifact-backed full-Kodak core comparison covers all 24 images, preserves the parameter-count constraint, and shows the paper's optimizer-level method substantially improving the ReLU MLP over Adam while closing part of the gap to the Fourier-feature baseline.

The method-agnostic documentation from the previous verifier was in good shape, and `python3 validate.py --compare` passed at the start of this audit.

## Issues Found

- Critical: `scripts/run.sh` had been repointed to a secondary, unreproduced expansion job. Because `scripts/reproduce.sh` delegates to `scripts/run.sh`, a fresh end-to-end reproduction would not rebuild the completed scored core artifacts.
- Critical: the evaluator still filtered scored methods to reproduced paper method identifiers plus an unfinished secondary special case. A future scientist emitting a new compatible method name could be ignored by `scripts/evaluate.sh`.
- Minor: `scoring/reference.json` contained an unreproduced secondary experiment absent from `scores.json` and `EXPERIMENTS.md`, changing the effective weight ratio for the completed gym surface.

No fabrication, method/eval import leak, `shared/` portability bug, wall-clock metric, or broken download URL was found.

## Fixes Applied

- Restored `scripts/run.sh` as the canonical resumable Kodak core runner used by `scripts/reproduce.sh`.
- Removed the unfinished secondary shard script and removed the unreproduced secondary experiment from `scoring/reference.json`.
- Restored completed-experiment weights to `image_overfitting_kodak = 0.7` and `image_overfitting_core_claim = 0.3`.
- Updated `eval/evaluate.py`, `eval/train/evaluate.py`, and `eval/test/evaluate.py` so they enumerate all compatible method artifacts for the scored experiments instead of filtering to fixed reproduced method names.
- Verified download URLs with `curl -I -L --max-time 15`: Kodak `kodim01`, Kodak `kodim24`, and the AlexNet LPIPS weight URL all returned HTTP 200.
- Re-ran `bash -n`, `python3 -m py_compile`, and `python3 validate.py --compare`.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can build on the reproduced method and full-Kodak artifacts. From-scratch agents can use the method-agnostic problem, data, evaluator, and scoring documents without solution leakage, and their compatible method artifacts will now be scored.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: image-overfitting core claim only; audio, geometry, CT, SISR, and NeRF results remain unreproduced reference context.
