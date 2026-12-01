# TCN test results: tcn_v2_ensplatt / loso6

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4, 5]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 13.3% [8.7%–18.5%] | 70.2% [62.6%–78.5%] | 93.3% [91.8%–94.8%] | 89.8% [88.0%–91.5%] | 0.119 | 0.946 | 35.9% [27.8%–44.8%] | 173/3025/2319/217 | fail (G1, G2_precision, G4) |
| dominant.location | 9.8% [5.8%–14.5%] | 59.5% [51.6%–69.3%] | 68.3% [63.6%–73.1%] | 64.5% [60.0%–69.1%] | 0.200 | 0.836 | 38.7% [32.3%–45.2%] | 173/2049/1804/633 | fail (G2_precision, G4) |
| dominant.orientation | 13.9% [9.2%–19.1%] | 52.5% [44.6%–63.5%] | 90.5% [87.8%–92.9%] | 87.2% [84.5%–89.8%] | 0.132 | 0.930 | 49.0% [41.8%–56.3%] | 173/1663/1451/486 | fail (G1, G2_precision, G4) |
| nondominant.handshape | 6.2% [2.7%–10.3%] | 42.0% [29.9%–62.9%] | 94.6% [91.4%–97.3%] | 94.6% [91.4%–97.3%] | 0.056 | 0.960 | 37.5% [7.1%–64.7%] | 146/444/444/16 | fail (G2_precision) |
| nondominant.location | 8.2% [4.1%–13.0%] | 24.5% [16.5%–39.9%] | 78.3% [73.7%–83.0%] | 78.3% [73.7%–83.0%] | 0.082 | 0.891 | 68.9% [55.8%–82.7%] | 146/323/323/45 | fail (G2_precision) |
| nondominant.orientation | 8.9% [4.8%–13.7%] | 21.1% [14.3%–34.5%] | 85.5% [80.5%–90.1%] | 85.5% [80.5%–90.1%] | 0.098 | 0.921 | 71.4% [40.0%–100.0%] | 146/269/269/7 | fail (G2_precision) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 80.6% (per seed ['80.6%']; n ≈ 5389); strict (no other flag): 57.3%; gate PASS
- Any assessed component flagged on a REAL correct clip: 43.4% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.956 | 16.8% | 3.5% | 0.477 / 0.487 | 0.742 (7656) |
