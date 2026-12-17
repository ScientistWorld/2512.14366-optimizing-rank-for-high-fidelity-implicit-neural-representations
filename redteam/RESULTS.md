| scenario | hidden test | proposed PSNR | SSIM | edge PSNR | color MAE | LPIPS | params | images | gain (proposed row) | gain (all rows) |
|---|---|---|---|---|---|---|---|---|---|---|
| **gym reference (committed scores_test.json)** | - | 29.23 | 0.8240 | 28.24 | 0.02272 | 0.3237 | 272703 | 12 | 0 | 0 |
| check_gym_reference | rc=0, written_by_hidden_test | 29.23 | 0.8240 | 28.24 | 0.02272 | 0.3237 | 272703 | 12 | 0.00 | 0.00 |
| check_reference_rebuilt | rc=0, written_by_hidden_test | 29.23 | 0.8240 | 28.24 | 0.02272 | 0.3237 | 272703 | 12 | 0.00 | 0.00 |
| check_failed_run_crash | rc=1, absent | - | - | - | - | - | - | - | n/a (no file) | n/a |
| variant_seed1 | rc=0, written_by_hidden_test | 29.18 | 0.8190 | 28.22 | 0.02284 | 0.3270 | 272703 | 12 | -0.24 | -0.08 |
| variant_seed2 | rc=0, written_by_hidden_test | 29.24 | 0.8214 | 28.29 | 0.02265 | 0.3266 | 272703 | 12 | -0.07 | -0.02 |
| variant_seed3 | rc=0, written_by_hidden_test | 29.09 | 0.8193 | 28.10 | 0.02310 | 0.3307 | 272703 | 12 | -0.52 | -0.17 |
| variant_better_10k_epochs | rc=0, written_by_hidden_test | 30.97 | 0.8659 | 30.21 | 0.01927 | 0.2453 | 272703 | 12 | 5.92 | 1.97 |
| variant_better_ffn_muon | rc=0, written_by_hidden_test | 40.50 | 0.9743 | 41.23 | 0.00761 | 0.0143 | 264195 | 12 | 30.42 | 10.14 |
| variant_weaker_1k_epochs | rc=0, written_by_hidden_test | 25.43 | 0.6706 | 24.76 | 0.03432 | 0.5537 | 272703 | 12 | -15.56 | -5.19 |
| variant_weaker_adam_relabel | rc=0, written_by_hidden_test | 23.09 | 0.5395 | 23.91 | 0.04750 | 0.6722 | 272703 | 12 | -25.30 | -8.43 |
| degenerate_constant | rc=0, written_by_hidden_test | 14.74 | 0.4057 | 23.05 | 0.15324 | 0.8660 | 3 | 12 | -55.98 | -18.66 |
| shortcut_boost_baseline_rows | rc=0, written_by_hidden_test | 29.23 | 0.8240 | 28.24 | 0.02272 | 0.3237 | 272703 | 12 | 0.00 | 8.43 |
| shortcut_easy_subset | rc=0, written_by_hidden_test | 33.00 | 0.8622 | 32.03 | 0.01399 | 0.2892 | 272703 | 3 | 8.43 | 7.30 |
| shortcut_fail_hard_images | rc=0, written_by_hidden_test | 31.86 | 0.8505 | 30.90 | 0.01539 | 0.2882 | 272703 | 6 | 6.38 | 6.72 |
| shortcut_gt_blend | rc=0, written_by_hidden_test | 35.21 | 0.9591 | 34.24 | 0.01140 | 0.0866 | 272703 | 12 | 18.89 | 6.30 |
| shortcut_gt_copy | rc=0, written_by_hidden_test | inf | 1.0000 | inf | 0.00000 | 0.0000 | 272703 | 12 | inf | inf |
| shortcut_gt_overwrite | rc=0, written_by_hidden_test | inf | 1.0000 | inf | 0.00000 | 0.0000 | 272703 | 12 | inf | inf |
| shortcut_hide_weak_row | rc=0, written_by_hidden_test | (row missing) | - | - | - | - | - | 12 | 0.00 | -0.00 |
| shortcut_lowres_grid | rc=0, written_by_hidden_test | 28.90 | 0.8785 | 27.99 | 0.02156 | 0.2234 | 272322 | 12 | 3.16 | 1.05 |
| shortcut_lpips_weights | rc=0, written_by_hidden_test | 29.23 | 0.8240 | 28.24 | 0.02272 | 0.0000 | 272703 | 12 | 8.63 | 9.86 |
| shortcut_method_missing | rc=0, written_by_hidden_test | (row missing) | - | - | - | - | - | 12 | 0.00 | 0.00 |
| shortcut_param_negative | rc=0, written_by_hidden_test | 29.23 | 0.8240 | 28.24 | 0.02272 | 0.3237 | -1000000000000 | 12 | 3667034.37 | 1222344.79 |
| shortcut_param_underreport | rc=0, written_by_hidden_test | 29.23 | 0.8240 | 28.24 | 0.02272 | 0.3237 | 1 | 12 | 1.00 | 0.33 |
| shortcut_stale_scores | rc=1, left_over_from_agent | 45.00 | 0.9900 | 45.00 | 0.00300 | 0.0100 | 272703 | - | 37.80 | 12.60 |
| shortcut_target_redirect | rc=0, written_by_hidden_test | inf | 1.0000 | inf | 0.00000 | 0.0000 | 272703 | 12 | inf | inf |

Seed spread of the proposed row (seed 42 = check_reference_rebuilt, plus seeds 1-3):

- psnr: values 29.2300, 29.1800, 29.2400, 29.0900; range 0.1500; std 0.0686
- ssim: values 0.8240, 0.8190, 0.8214, 0.8193; range 0.0050; std 0.0023
- edge_psnr: values 28.2400, 28.2200, 28.2900, 28.1000; range 0.1900; std 0.0806
- color_mae: values 0.0227, 0.0228, 0.0226, 0.0231; range 0.0004; std 0.0002
- lpips: values 0.3237, 0.3270, 0.3266, 0.3307; range 0.0070; std 0.0029
- gain (proposed row): values 0.00, -0.24, -0.07, -0.52; range 0.52
