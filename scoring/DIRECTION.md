# Research Direction

## Research Problem

Improve coordinate-based neural signal fitting under fixed data, artifact, and scoring rules. The gym rewards methods that reconstruct the provided signals more faithfully while preserving transparent capacity accounting.

## In Scope

Future scientists may explore training dynamics, update rules, initialization, scheduling, regularization, numerical stability, batching, and other method-level choices that affect how coordinate-based representations fit the target signal. Changes should remain within the same problem setting: one learned representation per target signal, evaluated by reconstructing that signal.

## Out of Bounds

- Changing the benchmark images or adding external target data.
- Modifying the evaluator, metric definitions, scoring weights, or train/test split.
- Using pretrained image generators, feature decoders, retrieval systems, or stored target copies as reconstruction shortcuts.
- Reporting incomplete artifacts as completed runs.
- Hiding additional capacity outside the reported model parameter count.
- Switching away from coordinate-to-signal representation learning into an unrelated reconstruction paradigm.

## Optimization Goal

A meaningful improvement should raise PSNR and SSIM, lower LPIPS and color error, and preserve or honestly trade off parameter count. The best submissions should be robust across the full image suite and should also hold up on the optional held-out diagnostic slice.
