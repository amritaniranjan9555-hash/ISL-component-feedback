# TCN test results: tcn_v3_ensplatt / merged5

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 6.9% [3.5%–11.0%] | 80.4% [72.1%–89.2%] | 87.4% [85.0%–89.6%] | 82.8% [80.2%–85.2%] | 0.160 | 0.931 | 25.0% [17.3%–33.3%] | 173/3038/2326/204 | fail (G4) |
| dominant.location | 16.8% [11.5%–22.5%] | 49.6% [43.5%–58.0%] | 71.8% [67.5%–75.9%] | 65.2% [60.8%–69.4%] | 0.135 | 0.868 | 49.4% [43.9%–54.5%] | 173/2202/1830/480 | fail (G1, G2_precision, G4) |
| dominant.orientation | 11.6% [6.9%–16.8%] | 52.4% [43.7%–64.6%] | 70.5% [64.6%–76.1%] | 67.6% [62.1%–73.1%] | 0.283 | 0.664 | 41.4% [34.5%–47.8%] | 173/1724/1494/425 | fail (G1, G2_precision, G4) |
| nondominant.handshape | 6.2% [2.7%–10.3%] | 41.6% [29.6%–62.2%] | 95.8% [91.6%–98.7%] | 95.8% [91.6%–98.7%] | 0.053 | 0.977 | 28.6% [0.0%–60.0%] | 146/453/453/7 | fail (G2_precision) |
| nondominant.location | 7.5% [3.4%–11.6%] | 24.8% [17.3%–39.0%] | 82.3% [78.0%–86.2%] | 82.3% [78.0%–86.2%] | 0.062 | 0.947 | 65.9% [50.0%–83.8%] | 146/327/327/41 | fail (G2_precision) |
| nondominant.orientation | 1.4% [0.0%–3.4%] | 57.7% [35.0%–99.5%] | 77.0% [70.3%–83.2%] | 77.0% [70.3%–83.2%] | 0.017 | 0.954 | 71.4% [57.1%–100.0%] | 146/269/269/7 | fail (G2_precision) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 82.5% (per seed ['82.5%']; n ≈ 5260); strict (no other flag): 59.5%; gate PASS
- Any assessed component flagged on a REAL correct clip: 37.0% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.947 | 12.7% | 5.2% | 0.477 / 0.486 | 0.754 (7656) |
