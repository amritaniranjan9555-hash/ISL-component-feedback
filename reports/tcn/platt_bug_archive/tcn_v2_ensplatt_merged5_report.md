# TCN test results: tcn_v2_ensplatt / merged5

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 7.5% [4.0%–11.6%] | 78.9% [70.5%–87.6%] | 85.7% [83.6%–87.8%] | 79.0% [76.5%–81.4%] | 0.167 | 0.920 | 28.9% [20.2%–37.7%] | 173/3038/2326/204 | fail (G2_precision, G4) |
| dominant.location | 9.8% [5.8%–14.5%] | 59.8% [51.9%–68.9%] | 66.2% [61.5%–70.7%] | 61.0% [56.5%–65.5%] | 0.263 | 0.820 | 41.7% [33.8%–49.3%] | 173/2202/1830/480 | fail (G2_precision, G4) |
| dominant.orientation | 11.0% [6.4%–15.6%] | 58.3% [49.1%–70.2%] | 88.0% [85.2%–90.9%] | 84.3% [81.5%–87.1%] | 0.165 | 0.904 | 48.7% [42.5%–54.7%] | 173/1724/1494/425 | fail (G1, G2_precision, G4) |
| nondominant.handshape | 4.8% [1.4%–8.2%] | 45.4% [31.2%–72.5%] | 82.6% [77.4%–87.5%] | 82.6% [77.4%–87.5%] | 0.136 | 0.950 | 28.6% [0.0%–75.0%] | 146/453/453/7 | fail (G2_precision, G4) |
| nondominant.location | 7.5% [3.4%–11.6%] | 24.7% [17.8%–37.8%] | 83.5% [79.6%–87.2%] | 83.5% [79.6%–87.2%] | 0.066 | 0.934 | 63.4% [54.1%–76.0%] | 146/327/327/41 | fail (G2_precision) |
| nondominant.orientation | 7.5% [3.4%–11.6%] | 19.2% [13.0%–30.9%] | 73.6% [66.8%–80.2%] | 73.6% [66.8%–80.2%] | 0.128 | 0.899 | 71.4% [40.0%–100.0%] | 146/269/269/7 | fail (G2_precision, G4) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 79.1% (per seed ['79.1%']; n ≈ 5315); strict (no other flag): 55.2%; gate fail
- Any assessed component flagged on a REAL correct clip: 40.5% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.918 | 16.2% | 1.7% | 0.471 / 0.486 | 0.759 (7656) |
