# Optimizing Rank for High-Fidelity Implicit Neural Representations

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.14366"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.14366-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.14366](https://arxiv.org/abs/2512.14366) |
|:---|:---|
| **Domain** | Computer Vision / Implicit Neural Representations |
| **TL;DR** | Using the Muon orthogonalizing optimizer instead of Adam preserves stable rank in INR training, enabling even vanilla ReLU MLPs to capture high-frequency signals with quality comparable to Fourier Feature Networks. |

## Summary

Implicit Neural Representations (INRs) parameterize signals as continuous functions via MLPs. Standard ReLU MLPs struggle to represent high-frequency details due to spectral bias. This paper shows the root cause is not architectural — it's *rank degradation during training* with standard optimizers like Adam. The proposed solution is the Muon optimizer, which applies near-orthogonal weight updates via Newton-Schulz iteration, preserving stable rank throughout training. On the Kodak image dataset, Muon improves ReLU MLP PSNR by ~7 dB over Adam, bringing it to parity with Fourier Feature Networks trained with Adam. The approach generalizes across all INR architectures and modalities including audio, 3D shapes, CT reconstruction, and NeRF.

## The paper's method

The paper proposes that **vanilla ReLU MLPs can represent high-frequency signals when trained with orthogonalizing optimizers**, specifically Muon. The core insight is that the inability of standard MLPs to fit high-frequency content is not an architectural limitation but a symptom of **stable rank degradation during training**. Muon preserves high stable rank through near-orthogonal weight updates, enabling ReLU MLPs to match the quality of Fourier Feature Networks trained with Adam.

## Key results of the paper

- **Image Overfitting (Kodak)**: ReLU MLP + Muon achieves 30.04 dB PSNR vs 22.83 dB with Adam — a 7.2 dB improvement that matches ReLU FFN + Adam
- **Audio Overfitting (Bach)**: ReLU FFN + Muon achieves 19.71 dB SNR vs 8.23 dB with Adam — an 11.5 dB improvement
- **Inverse Problems**: Muon consistently improves CT reconstruction, super-resolution, and NeRF across all architectures
- **Architecture Agnostic**: Muon benefits all INR architectures (ReLU MLP, ReLU FFN, Gaussian MLP, SIREN, WIRE, FINER), with largest gains on ReLU-based INRs

## Run it

```bash
pip install sciworld
sw research 2512.14366 --mode innovate --agent claude-code
sw evaluate 2512.14366
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

