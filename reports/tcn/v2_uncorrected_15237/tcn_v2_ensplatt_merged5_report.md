# TCN test results: tcn_v2_ensplatt / merged5

Seeds ['ens']; folds per seed [0, 1, 2, 3, 4]. Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; real recordings (T3) are not yet evaluated.

| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |
|---|---|---|---|---|---|---|---|---|---|
| dominant.handshape | 5.2% [2.3%–8.7%] | 55.1% [43.2%–74.1%] | 19.1% [13.6%–24.9%] | 18.8% [13.4%–24.4%] | 0.167 | 0.877 | 11.8% [5.0%–18.7%] | 173/3038/2326/204 | fail (G2_precision, G2_recall, G4) |
| dominant.location | 4.6% [1.7%–8.1%] | 51.3% [40.9%–66.2%] | 26.4% [20.3%–32.8%] | 23.4% [17.7%–29.3%] | 0.263 | 0.761 | 35.2% [26.4%–43.6%] | 173/2202/1830/480 | fail (G2_precision, G2_recall, G4) |
| dominant.orientation | 0.0% [0.0%–0.0%] | 99.6% [98.6%–100.0%] | 15.1% [9.9%–20.8%] | 13.7% [8.9%–19.1%] | 0.165 | 0.860 | 13.6% [7.9%–19.6%] | 173/1724/1494/425 | fail (G2_recall, G4) |
| nondominant.handshape | 5.5% [2.1%–9.6%] | 28.0% [17.5%–48.5%] | 43.9% [30.5%–58.4%] | 43.9% [30.5%–58.4%] | 0.136 | 0.912 | 28.6% [0.0%–75.0%] | 146/453/453/7 | fail (G2_precision, G2_recall, G4) |
| nondominant.location | 7.5% [3.4%–11.6%] | 21.5% [15.4%–33.9%] | 69.7% [59.5%–78.5%] | 69.7% [59.5%–78.5%] | 0.066 | 0.932 | 36.6% [17.9%–60.0%] | 146/327/327/41 | fail (G2_precision) |
| nondominant.orientation | 2.1% [0.0%–4.8%] | 21.7% [12.5%–100.0%] | 23.0% [12.2%–35.3%] | 23.0% [12.2%–35.3%] | 0.128 | 0.862 | 42.9% [0.0%–85.7%] | 146/269/269/7 | fail (G2_precision, G2_recall, G4) |

- G3 attribution (top-1, single clear errors with >= 1 flag): 59.1% (per seed ['59.1%']; n ≈ 2342); strict (no other flag): 49.1%; gate fail
- Any assessed component flagged on a REAL correct clip: 20.8% (n = 173)
- Not assessed: dominant.movement (measure failed its pre-declared check); nondominant.movement (no data)

## Sign match (per seed)

| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |
|---|---|---|---|---|---|
| ens | 0.846 | 2.3% | 65.3% | 0.484 / 0.504 | 0.731 (7656) |
