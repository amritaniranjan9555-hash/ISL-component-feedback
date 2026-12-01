# TCN test results: tcn_v3_ensplatt / loso6

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4, 5]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 9.8% [5.8%–14.5%] | 74.2% [66.1%–83.3%] | 89.1% [86.9%–91.2%] | 85.4% [82.9%–87.8%] | 0.137 | 0.941 | 24.9% [17.5%–32.9%] | 173/3025/2319/217 | fail (G2_precision, G4) |
| dominant.location | 24.3% [17.9%–30.6%] | 36.4% [30.9%–42.8%] | 61.9% [55.7%–67.8%] | 58.9% [53.2%–64.4%] | 0.310 | 0.648 | 45.0% [39.7%–50.0%] | 173/2049/1804/633 | fail (G1, G2_precision, G4) |
| dominant.orientation | 10.4% [5.8%–15.0%] | 54.8% [45.8%–66.9%] | 70.4% [64.1%–76.0%] | 67.3% [61.2%–72.9%] | 0.274 | 0.723 | 36.0% [28.8%–43.0%] | 173/1663/1451/486 | fail (G1, G2_precision, G4) |
| nondominant.handshape | 6.8% [2.7%–11.0%] | 39.0% [27.5%–57.1%] | 95.9% [93.0%–98.2%] | 95.9% [93.0%–98.2%] | 0.039 | 0.987 | 31.2% [7.1%–56.2%] | 146/444/444/16 | fail (G2_precision) |
| nondominant.location | 11.0% [6.2%–16.4%] | 19.7% [13.9%–29.4%] | 81.4% [76.2%–86.5%] | 81.4% [76.2%–86.5%] | 0.109 | 0.903 | 68.9% [54.5%–84.8%] | 146/323/323/45 | fail (G1, G2_precision, G4) |
| nondominant.orientation | 5.5% [2.1%–9.6%] | 32.0% [20.4%–54.8%] | 88.1% [83.2%–92.5%] | 88.1% [83.2%–92.5%] | 0.033 | 0.966 | 71.4% [57.1%–100.0%] | 146/269/269/7 | fail (G2_precision) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 79.5% (per seed ['79.5%']; n ≈ 5099); strict (no other flag): 51.3%; gate fail
- Any assessed component flagged on a REAL correct clip: 45.7% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.985 | 12.7% | 4.0% | 0.472 / 0.480 | 0.708 (7656) |
