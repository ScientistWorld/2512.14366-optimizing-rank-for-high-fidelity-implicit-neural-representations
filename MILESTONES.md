# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-04 07:38] - none
- Read the paper and drafted the method-agnostic problem and evaluation briefings.
- Identified the core claim: Muon-trained ReLU MLP INRs improve image overfitting quality while keeping the ReLU MLP parameter budget fixed.

### [2026-04-16 22:16] - method_runs
- Implemented the paper's INR architectures and Muon optimizer path in `method/`.
- Completed end-to-end Kodak image overfitting runs on a reduced image subset.
- Existing results show ReLU MLP + Muon improves over ReLU MLP + Adam on the reproduced subset, but the repaired method-agnostic artifact/evaluation path still needs compute-node verification before claiming `core_claim`.

### [2026-04-17 04:33] - method_runs
- Reworked evaluation so `eval/` scores saved prediction artifacts without importing `method/`.
- Added checkpoint export code to render legacy method checkpoints into reusable prediction records.
- Updated scoring files so every target has matching reference and reproduced score entries, including the parameter-count constraint.
