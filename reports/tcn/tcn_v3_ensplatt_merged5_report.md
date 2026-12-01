# TCN test results: tcn_v3_ensplatt / merged5

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 6.9% [3.5%–11.0%] | 80.4% [72.1%–89.2%] | 87.4% [85.0%–89.6%] | 82.8% [80.2%–85.2%] | 0.042 | 0.959 | 25.0% [17.3%–33.3%] | 173/3038/2326/204 | PASS |
| dominant.location | 16.8% [11.5%–22.5%] | 49.6% [43.5%–58.0%] | 71.8% [67.5%–75.9%] | 65.2% [60.8%–69.4%] | 0.070 | 0.886 | 49.4% [43.9%–54.5%] | 173/2202/1830/480 | fail (G1, G2_precision) |
| dominant.orientation | 10.4% [5.8%–15.6%] | 60.2% [50.6%–72.2%] | 88.9% [86.3%–91.4%] | 84.9% [82.2%–87.5%] | 0.054 | 0.948 | 50.6% [45.1%–55.6%] | 173/1724/1494/425 | fail (G1, G2_precision) |
| nondominant.handshape | 6.2% [2.7%–10.3%] | 41.6% [29.6%–62.2%] | 95.8% [91.6%–98.7%] | 95.8% [91.6%–98.7%] | 0.029 | 0.990 | 28.6% [0.0%–60.0%] | 146/453/453/7 | fail (G2_precision) |
| nondominant.location | 7.5% [3.4%–11.6%] | 24.8% [17.3%–39.0%] | 82.3% [78.0%–86.2%] | 82.3% [78.0%–86.2%] | 0.050 | 0.949 | 65.9% [50.0%–83.8%] | 146/327/327/41 | fail (G2_precision) |
| nondominant.orientation | 1.4% [0.0%–3.4%] | 57.7% [35.0%–99.5%] | 77.0% [70.3%–83.2%] | 77.0% [70.3%–83.2%] | 0.012 | 0.966 | 71.4% [57.1%–100.0%] | 146/269/269/7 | fail (G2_precision) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 86.7% (per seed ['86.7%']; n ≈ 5330); strict (no other flag): 60.5%; gate PASS
- Any assessed component flagged on a REAL correct clip: 37.0% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.975 | 12.7% | 5.2% | 0.461 / 0.471 | 0.814 (7656) |
