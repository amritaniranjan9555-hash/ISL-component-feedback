# TCN test results: tcn_v1 / loso6

Seeds [0, 1, 2]; folds per seed [0, 1, 2, 3, 4, 5]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 10.0% [6.7%–13.9%] | 75.4% [68.6%–81.8%] | 87.4% [85.7%–89.0%] | 82.3% [80.5%–84.2%] | 0.212 | 0.946 | 28.6% [22.4%–35.8%] | 173/3025/2319/217 | fail (G1, G2_precision, G4) |
| dominant.location | 10.4% [6.7%–14.3%] | 56.6% [49.5%–63.6%] | 61.4% [56.1%–66.4%] | 58.0% [53.1%–62.8%] | 0.189 | 0.880 | 39.9% [33.9%–45.9%] | 173/2049/1804/633 | fail (G1, G2_precision, G2_recall, G4) |
| dominant.orientation | 14.3% [10.2%–19.1%] | 52.1% [44.6%–60.4%] | 85.4% [82.5%–88.1%] | 81.8% [78.8%–84.7%] | 0.246 | 0.930 | 47.9% [41.1%–54.5%] | 173/1663/1451/486 | fail (G1, G2_precision, G4) |
| nondominant.handshape | 6.4% [3.9%–9.1%] | 42.0% [29.4%–53.4%] | 84.2% [80.5%–87.9%] | 84.2% [80.5%–87.9%] | 0.153 | 0.970 | 27.1% [11.7%–43.2%] | 146/444/444/16 | fail (G1, G2_precision, G4) |
| nondominant.location | 6.2% [3.4%–8.9%] | 28.5% [20.5%–39.6%] | 75.7% [71.2%–80.1%] | 75.7% [71.2%–80.1%] | 0.123 | 0.936 | 69.6% [58.0%–80.5%] | 146/323/323/45 | fail (G2_precision, G4) |
| nondominant.orientation | 6.6% [3.4%–9.8%] | 24.3% [16.6%–36.3%] | 75.8% [70.6%–81.1%] | 75.8% [70.6%–81.1%] | 0.111 | 0.958 | 71.4% [60.0%–100.0%] | 146/269/269/7 | fail (G2_precision, G4) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 82.3% (per seed ['83.3%', '81.7%', '81.9%']; n ≈ 5013); strict (no other flag): 58.2%; gate PASS
- Any assessed component flagged on a REAL correct clip: 39.7% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| 0 | 0.960 | 17.9% | 8.1% | 0.474 / 0.479 | 0.744 (7656) |
| 1 | 0.979 | 11.0% | 5.8% | 0.466 / 0.475 | 0.752 (7656) |
| 2 | 0.969 | 19.1% | 3.5% | 0.476 / 0.484 | 0.739 (7656) |
