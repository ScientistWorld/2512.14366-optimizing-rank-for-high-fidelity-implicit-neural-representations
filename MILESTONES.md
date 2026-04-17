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

### [2026-04-17 04:40] - method_runs
- Audited the continuation workspace and found the previous Muon parameter split was too broad: input/output weight matrices were also receiving Muon updates.
- Fixed the optimizer routing so only hidden Linear weights use Muon and auxiliary Adam handles input/output weights and biases, matching the paper.
- Replaced the synthetic Kodak substitute with the real Kodak image suite from the verified `r0k.us` source.
- Prepared a new compute job to regenerate the core-claim scores from scratch on real Kodak `kodim01`.

### [2026-04-17 05:09] - method_runs
- Cancelled the first repaired compute run after logs showed the Muon trajectory collapsed while the Adam baseline trained normally.
- Diagnosed an additional implementation mismatch: the local MLPs had one extra hidden-to-hidden Linear layer, giving 272,703 ReLU MLP parameters instead of the paper/reference 182,403.
- Corrected the INR layer counts and added run-time assertions for the paper's ReLU MLP and ReLU FFN parameter budgets before the next submitted run.
