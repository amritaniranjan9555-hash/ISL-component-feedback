# TCN test results: tcn_v3_ensplatt / loso6

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4, 5]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 9.8% [5.8%–14.5%] | 74.2% [66.1%–83.3%] | 89.1% [86.9%–91.2%] | 85.4% [82.9%–87.8%] | 0.060 | 0.958 | 24.9% [17.5%–32.9%] | 173/3025/2319/217 | fail (G2_precision) |
| dominant.location | 17.3% [11.6%–23.1%] | 49.8% [43.5%–58.3%] | 78.5% [74.9%–81.9%] | 74.1% [70.5%–77.5%] | 0.067 | 0.908 | 46.8% [41.6%–51.4%] | 173/2049/1804/633 | fail (G1, G2_precision) |
| dominant.orientation | 9.2% [5.2%–13.9%] | 63.0% [53.4%–75.4%] | 89.4% [87.1%–91.6%] | 85.3% [82.7%–87.7%] | 0.044 | 0.960 | 44.0% [37.1%–50.2%] | 173/1663/1451/486 | fail (G2_precision) |
| nondominant.handshape | 6.8% [2.7%–11.0%] | 39.0% [27.5%–57.1%] | 95.9% [93.0%–98.2%] | 95.9% [93.0%–98.2%] | 0.028 | 0.991 | 31.2% [7.1%–56.2%] | 146/444/444/16 | fail (G2_precision) |
| nondominant.location | 11.0% [6.2%–16.4%] | 19.7% [13.9%–29.4%] | 81.4% [76.2%–86.5%] | 81.4% [76.2%–86.5%] | 0.079 | 0.933 | 68.9% [54.5%–84.8%] | 146/323/323/45 | fail (G1, G2_precision) |
| nondominant.orientation | 5.5% [2.1%–9.6%] | 32.0% [20.4%–54.8%] | 88.1% [83.2%–92.5%] | 88.1% [83.2%–92.5%] | 0.025 | 0.983 | 71.4% [57.1%–100.0%] | 146/269/269/7 | fail (G2_precision) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 87.8% (per seed ['87.8%']; n ≈ 5316); strict (no other flag): 60.3%; gate PASS
- Any assessed component flagged on a REAL correct clip: 38.7% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.991 | 12.7% | 4.0% | 0.471 / 0.480 | 0.792 (7656) |
