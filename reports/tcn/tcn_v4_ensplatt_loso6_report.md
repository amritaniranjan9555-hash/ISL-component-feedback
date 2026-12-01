# TCN test results: tcn_v4_ensplatt / loso6

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4, 5]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 13.9% [8.7%–19.1%] | 68.1% [61.1%–76.1%] | 92.3% [90.8%–93.8%] | 89.5% [87.6%–91.2%] | 0.045 | 0.963 | 34.1% [26.4%–42.9%] | 173/3025/2319/217 | fail (G1, G2_precision) |
| dominant.location | 13.9% [8.7%–19.1%] | 50.2% [44.0%–58.6%] | 64.7% [59.5%–69.4%] | 60.9% [56.0%–65.5%] | 0.060 | 0.886 | 32.7% [26.8%–38.4%] | 173/2049/1804/633 | fail (G1, G2_precision) |
| dominant.movement | 2.3% [0.6%–4.6%] | 52.5% [39.3%–73.1%] | 19.2% [14.3%–24.3%] | 18.1% [13.4%–22.9%] | 0.014 | 0.735 | 5.6% [2.2%–10.0%] | 173/1383/1124/195 | fail (G2_precision, G2_recall) |
| dominant.orientation | 10.4% [5.8%–15.0%] | 59.5% [51.1%–70.8%] | 89.5% [86.8%–91.8%] | 85.9% [83.0%–88.7%] | 0.033 | 0.966 | 52.1% [44.6%–59.1%] | 173/1663/1451/486 | fail (G1, G2_precision) |
| nondominant.handshape | 8.9% [4.8%–13.7%] | 32.2% [22.4%–48.8%] | 86.5% [81.3%–91.6%] | 86.5% [81.3%–91.6%] | 0.031 | 0.979 | 37.5% [12.5%–66.7%] | 146/444/444/16 | fail (G2_precision) |
| nondominant.location | 8.2% [4.1%–13.0%] | 23.9% [16.7%–37.1%] | 81.1% [76.2%–85.9%] | 81.1% [76.2%–85.9%] | 0.040 | 0.956 | 88.9% [78.7%–100.0%] | 146/323/323/45 | fail (G2_precision) |
| nondominant.orientation | 6.2% [2.7%–10.3%] | 26.3% [17.0%–42.6%] | 78.8% [71.5%–85.7%] | 78.8% [71.5%–85.7%] | 0.022 | 0.973 | 71.4% [57.1%–100.0%] | 146/269/269/7 | fail (G2_precision) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 81.2% (per seed ['81.2%']; n ≈ 5792); strict (no other flag): 52.5%; gate PASS
- Any assessed component flagged on a REAL correct clip: 39.9% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.984 | 11.0% | 4.0% | 0.477 / 0.480 | 0.724 (9040) |
