# TCN test results: tcn_v4_ensplatt / merged5

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 9.2% [5.2%–13.9%] | 74.2% [66.4%–82.6%] | 91.8% [90.2%–93.3%] | 88.0% [86.2%–89.7%] | 0.027 | 0.966 | 32.4% [24.3%–41.1%] | 173/3038/2326/204 | fail (G2_precision) |
| dominant.location | 13.9% [9.2%–19.1%] | 51.6% [45.2%–59.8%] | 64.5% [60.0%–68.9%] | 58.2% [53.7%–62.7%] | 0.061 | 0.867 | 41.0% [34.5%–47.5%] | 173/2202/1830/480 | fail (G1, G2_precision) |
| dominant.movement | 5.2% [2.3%–8.7%] | 35.3% [27.3%–46.3%] | 20.7% [15.7%–26.2%] | 19.9% [15.1%–25.1%] | 0.045 | 0.720 | 6.3% [2.8%–10.8%] | 173/1340/1095/189 | fail (G2_precision, G2_recall) |
| dominant.orientation | 11.6% [6.9%–16.2%] | 56.2% [48.3%–67.2%] | 89.4% [87.2%–91.5%] | 85.6% [83.1%–87.8%] | 0.047 | 0.947 | 54.1% [47.9%–60.1%] | 173/1724/1494/425 | fail (G1, G2_precision) |
| nondominant.handshape | 3.4% [0.7%–6.8%] | 56.0% [39.7%–80.7%] | 92.3% [87.8%–95.8%] | 92.3% [87.8%–95.8%] | 0.022 | 0.987 | 0.0% [0.0%–0.0%] | 146/453/453/7 | fail (G2_precision) |
| nondominant.location | 6.8% [2.7%–11.0%] | 25.6% [17.8%–40.1%] | 82.9% [78.3%–87.1%] | 82.9% [78.3%–87.1%] | 0.049 | 0.952 | 90.2% [79.5%–100.0%] | 146/327/327/41 | fail (G2_precision) |
| nondominant.orientation | 3.4% [0.7%–6.8%] | 35.2% [22.7%–63.0%] | 77.0% [69.9%–83.0%] | 77.0% [69.9%–83.0%] | 0.024 | 0.948 | 71.4% [57.1%–100.0%] | 146/269/269/7 | fail (G2_precision) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 79.7% (per seed ['79.7%']; n ≈ 5990); strict (no other flag): 50.9%; gate fail
- Any assessed component flagged on a REAL correct clip: 37.6% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.983 | 9.8% | 4.0% | 0.472 / 0.480 | 0.747 (9040) |
