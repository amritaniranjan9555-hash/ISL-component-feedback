# TCN test results: tcn_v1 / merged5

Seeds [0, 1, 2]; folds per seed [0, 1, 2, 3, 4]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 6.0% [3.5%–8.9%] | 80.8% [73.9%–88.0%] | 78.7% [76.2%–81.1%] | 73.1% [70.6%–75.8%] | 0.213 | 0.941 | 25.3% [18.3%–32.5%] | 173/3038/2326/204 | fail (G2_precision, G2_recall, G4) |
| dominant.location | 8.9% [5.6%–12.5%] | 57.7% [50.0%–65.7%] | 54.7% [49.5%–59.8%] | 49.1% [44.2%–54.1%] | 0.229 | 0.860 | 42.6% [35.4%–49.6%] | 173/2202/1830/480 | fail (G1, G2_precision, G2_recall, G4) |
| dominant.orientation | 11.6% [7.9%–16.0%] | 59.2% [49.7%–66.5%] | 85.0% [82.0%–88.0%] | 81.2% [78.3%–84.1%] | 0.264 | 0.930 | 49.5% [43.9%–54.8%] | 173/1724/1494/425 | fail (G1, G2_precision, G4) |
| nondominant.handshape | 6.6% [4.3%–9.4%] | 52.8% [28.9%–51.3%] | 82.6% [78.5%–86.1%] | 82.6% [78.5%–86.1%] | 0.179 | 0.967 | 9.5% [0.0%–20.0%] | 146/453/453/7 | fail (G1, G2_precision, G4) |
| nondominant.location | 8.7% [5.3%–12.3%] | 23.7% [16.5%–31.8%] | 79.5% [75.7%–83.2%] | 79.5% [75.7%–83.2%] | 0.138 | 0.927 | 69.1% [57.0%–81.3%] | 146/327/327/41 | fail (G1, G2_precision, G4) |
| nondominant.orientation | 6.6% [3.9%–9.4%] | 40.8% [12.6%–25.5%] | 55.5% [47.7%–62.7%] | 55.5% [47.7%–62.7%] | 0.201 | 0.917 | 71.4% [60.0%–100.0%] | 146/269/269/7 | fail (G1, G2_precision, G2_recall, G4) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 77.3% (per seed ['80.6%', '76.6%', '74.8%']; n ≈ 4991); strict (no other flag): 55.1%; gate fail
- Any assessed component flagged on a REAL correct clip: 38.5% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| 0 | 0.968 | 9.2% | 7.5% | 0.460 / 0.474 | 0.765 (7656) |
| 1 | 0.974 | 6.4% | 5.8% | 0.455 / 0.472 | 0.766 (7656) |
| 2 | 0.948 | 23.7% | 4.6% | 0.476 / 0.475 | 0.750 (7656) |
