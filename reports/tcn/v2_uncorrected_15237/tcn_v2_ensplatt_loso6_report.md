# TCN test results: tcn_v2_ensplatt / loso6

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4, 5]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 5.2% [2.3%–8.7%] | 55.1% [43.2%–74.1%] | 19.2% [13.7%–25.0%] | 18.8% [13.5%–24.6%] | 0.119 | 0.914 | 11.1% [5.1%–18.7%] | 173/3025/2319/217 | fail (G2_precision, G2_recall, G4) |
| dominant.location | 4.6% [1.7%–8.1%] | 56.7% [45.9%–71.0%] | 33.9% [27.2%–40.7%] | 31.4% [25.0%–37.8%] | 0.200 | 0.802 | 32.4% [25.3%–39.6%] | 173/2049/1804/633 | fail (G2_precision, G2_recall, G4) |
| dominant.orientation | 9.8% [5.8%–14.5%] | 43.0% [34.7%–56.4%] | 41.8% [34.4%–48.9%] | 41.0% [33.7%–48.0%] | 0.132 | 0.913 | 28.0% [20.9%–35.2%] | 173/1663/1451/486 | fail (G2_precision, G2_recall, G4) |
| nondominant.handshape | 6.8% [3.4%–11.0%] | 39.9% [28.3%–58.7%] | 96.2% [93.2%–98.4%] | 96.2% [93.2%–98.4%] | 0.056 | 0.962 | 37.5% [7.1%–64.7%] | 146/444/444/16 | fail (G2_precision) |
| nondominant.location | 7.5% [3.4%–11.6%] | 17.1% [10.5%–29.3%] | 45.5% [33.3%–58.5%] | 45.5% [33.3%–58.5%] | 0.082 | 0.873 | 48.9% [25.0%–73.1%] | 146/323/323/45 | fail (G2_precision, G2_recall) |
| nondominant.orientation | 7.5% [3.4%–11.6%] | 16.3% [10.0%–28.7%] | 50.9% [37.2%–64.8%] | 50.9% [37.2%–64.8%] | 0.098 | 0.911 | 42.9% [0.0%–85.7%] | 146/269/269/7 | fail (G2_precision, G2_recall) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 61.7% (per seed ['61.7%']; n ≈ 3140); strict (no other flag): 47.5%; gate fail
- Any assessed component flagged on a REAL correct clip: 31.8% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.940 | 16.8% | 37.0% | 0.484 / 0.496 | 0.726 (7656) |
