# Rule-based component baseline on synthetic errors (55_thank_you)

1121 synthetic attempts (674 unambiguous), leave-one-session-out. **Synthetic data; not learner accuracy.** A component is predicted as an error when its band is `outside` and its status is `assessed`.

## baseline — unambiguous only (n=674)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 0.66 | 0.58 | 0.62 | 0.26 | 316 |
| location | 0.52 | 0.82 | 0.63 | 0.20 | 137 |
| movement | 0.17 | 0.60 | 0.26 | 0.28 | 58 |
| orientation | 0.55 | 0.74 | 0.63 | 0.25 | 197 |
| macro F1 | | | 0.54 | | |

Correct examples flagged on ≥1 component: 0.26 (n=57)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 57 | 0.21 | 0.18 | 0.26 | 0.21 | 0.74 |
| handshape_only | 269 | 0.56 | 0.16 | 0.27 | 0.22 | 0.44 |
| location_only | 91 | 0.19 | 0.80 | 0.29 | 0.22 | 0.19 |
| movement_only | 39 | 0.59 | 0.49 | 0.62 | 0.64 | 0.28 |
| orientation_only | 146 | 0.23 | 0.16 | 0.29 | 0.69 | 0.29 |
| multiple | 72 | 0.58 | 0.68 | 0.39 | 0.68 | 0.08 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S1 (n=137): 0.00 / 0.00 / 0.48
- S2 (n=173): 1.00 / 0.88 / 0.96
- S3 (n=130): 0.00 / 0.00 / 0.38
- S4 (n=100): 0.00 / 0.01 / 0.65
- S5 (n=99): 0.00 / 0.00 / 0.54
- S6 (n=35): 1.00 / 0.48 / 0.96

Detection rate by severity (1 mild, 2 moderate, 3 severe):

- handshape: severity_1: 0.49 (n=79), severity_2: 0.53 (n=115), severity_3: 0.69 (n=122); Spearman(severity, percentile) = 0.25
- location: severity_1: 0.33 (n=3), severity_2: 0.63 (n=59), severity_3: 1.00 (n=75); Spearman(severity, percentile) = 0.37
- movement: severity_1: 1.00 (n=6), severity_2: 0.63 (n=19), severity_3: 0.52 (n=33); Spearman(severity, percentile) = -0.19
- orientation: severity_1: 0.41 (n=32), severity_2: 0.68 (n=81), severity_3: 0.92 (n=84); Spearman(severity, percentile) = 0.49

## baseline — all (n=1121)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 0.57 | 0.55 | 0.56 | 0.20 | 372 |
| location | 0.55 | 0.68 | 0.61 | 0.17 | 261 |
| movement | 0.30 | 0.23 | 0.26 | 0.27 | 372 |
| orientation | 0.50 | 0.66 | 0.57 | 0.21 | 268 |
| macro F1 | | | 0.50 | | |

Correct examples flagged on ≥1 component: 0.26 (n=57)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 57 | 0.21 | 0.18 | 0.26 | 0.21 | 0.74 |
| handshape_only | 285 | 0.53 | 0.16 | 0.26 | 0.21 | 0.47 |
| location_only | 171 | 0.20 | 0.62 | 0.26 | 0.21 | 0.37 |
| movement_only | 285 | 0.20 | 0.18 | 0.22 | 0.21 | 0.70 |
| orientation_only | 171 | 0.21 | 0.16 | 0.26 | 0.61 | 0.37 |
| multiple | 152 | 0.44 | 0.54 | 0.26 | 0.53 | 0.18 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S1 (n=236): 0.00 / 0.00 / 0.28
- S2 (n=236): 1.00 / 0.85 / 0.93
- S3 (n=236): 0.00 / 0.00 / 0.23
- S4 (n=177): 0.00 / 0.02 / 0.41
- S5 (n=177): 0.00 / 0.00 / 0.33
- S6 (n=59): 1.00 / 0.50 / 0.90

Abstention rate (baseline): handshape 0.00, location 0.00, movement 0.00, orientation 0.00

## session_min — unambiguous only (n=674)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 0.62 | 0.45 | 0.52 | 0.25 | 316 |
| location | 0.51 | 0.80 | 0.62 | 0.20 | 137 |
| movement | 0.18 | 0.55 | 0.27 | 0.23 | 58 |
| orientation | 0.55 | 0.59 | 0.57 | 0.20 | 197 |
| macro F1 | | | 0.50 | | |

Correct examples flagged on ≥1 component: 0.21 (n=57)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 57 | 0.19 | 0.18 | 0.21 | 0.16 | 0.79 |
| handshape_only | 269 | 0.42 | 0.16 | 0.22 | 0.16 | 0.58 |
| location_only | 91 | 0.19 | 0.78 | 0.27 | 0.15 | 0.22 |
| movement_only | 39 | 0.51 | 0.51 | 0.56 | 0.59 | 0.31 |
| orientation_only | 146 | 0.23 | 0.16 | 0.23 | 0.53 | 0.45 |
| multiple | 72 | 0.51 | 0.64 | 0.35 | 0.61 | 0.12 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S1 (n=137): 0.00 / 0.00 / 0.32
- S2 (n=173): 0.75 / 0.76 / 0.94
- S3 (n=130): 0.00 / 0.01 / 0.28
- S4 (n=100): 0.00 / 0.00 / 0.42
- S5 (n=99): 0.00 / 0.00 / 0.39
- S6 (n=35): 1.00 / 0.48 / 0.93

Detection rate by severity (1 mild, 2 moderate, 3 severe):

- handshape: severity_1: 0.25 (n=79), severity_2: 0.43 (n=115), severity_3: 0.60 (n=122); Spearman(severity, percentile) = 0.36
- location: severity_1: 0.33 (n=3), severity_2: 0.61 (n=59), severity_3: 0.96 (n=75); Spearman(severity, percentile) = 0.46
- movement: severity_1: 1.00 (n=6), severity_2: 0.47 (n=19), severity_3: 0.52 (n=33); Spearman(severity, percentile) = -0.26
- orientation: severity_1: 0.34 (n=32), severity_2: 0.51 (n=81), severity_3: 0.77 (n=84); Spearman(severity, percentile) = 0.41

## session_min — all (n=1121)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 0.53 | 0.44 | 0.48 | 0.19 | 372 |
| location | 0.55 | 0.62 | 0.59 | 0.15 | 261 |
| movement | 0.32 | 0.21 | 0.25 | 0.23 | 372 |
| orientation | 0.51 | 0.53 | 0.52 | 0.16 | 268 |
| macro F1 | | | 0.46 | | |

Correct examples flagged on ≥1 component: 0.21 (n=57)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 57 | 0.19 | 0.18 | 0.21 | 0.16 | 0.79 |
| handshape_only | 285 | 0.41 | 0.16 | 0.21 | 0.16 | 0.59 |
| location_only | 171 | 0.20 | 0.57 | 0.25 | 0.16 | 0.43 |
| movement_only | 285 | 0.18 | 0.14 | 0.21 | 0.16 | 0.75 |
| orientation_only | 171 | 0.21 | 0.16 | 0.21 | 0.48 | 0.51 |
| multiple | 152 | 0.39 | 0.49 | 0.24 | 0.45 | 0.24 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S1 (n=236): 0.00 / 0.00 / 0.19
- S2 (n=236): 0.75 / 0.73 / 0.90
- S3 (n=236): 0.00 / 0.00 / 0.18
- S4 (n=177): 0.00 / 0.00 / 0.26
- S5 (n=177): 0.00 / 0.00 / 0.22
- S6 (n=59): 1.00 / 0.45 / 0.92

Abstention rate (session_min): handshape 0.00, location 0.00, movement 0.00, orientation 0.00

