# Rule-based component baseline on synthetic errors (55_thank_you_diagnostic)

44 synthetic attempts (32 unambiguous), leave-one-session-out. **Synthetic data; not learner accuracy.** A component is predicted as an error when its band is `outside` and its status is `assessed`.

## baseline — unambiguous only (n=32)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 1.00 | 0.64 | 0.78 | 0.00 | 14 |
| location | 1.00 | 1.00 | 1.00 | 0.00 | 8 |
| movement | – | 0.00 | – | 0.00 | 1 |
| orientation | 1.00 | 0.90 | 0.95 | 0.00 | 10 |
| macro F1 | | | 0.91 | | |

Correct examples flagged on ≥1 component: 0.00 (n=6)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| handshape_only | 10 | 0.50 | 0.00 | 0.00 | 0.00 | 0.50 |
| location_only | 3 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| movement_only | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| orientation_only | 6 | 0.00 | 0.00 | 0.00 | 0.83 | 0.17 |
| multiple | 6 | 0.67 | 0.83 | 0.00 | 0.67 | 0.00 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S4 (n=16): 0.00 / 0.00 / 0.80
- S5 (n=16): 0.00 / 0.00 / 0.50

Detection rate by severity (1 mild, 2 moderate, 3 severe):

- handshape: severity_2: 0.55 (n=11), severity_3: 1.00 (n=3); Spearman(severity, percentile) = 0.43
- location: severity_2: 1.00 (n=3), severity_3: 1.00 (n=5); Spearman(severity, percentile) = nan
- movement: severity_2: 0.00 (n=1)
- orientation: severity_2: 0.88 (n=8), severity_3: 1.00 (n=2); Spearman(severity, percentile) = 0.25

## baseline — all (n=44)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 1.00 | 0.64 | 0.78 | 0.00 | 14 |
| location | 0.91 | 0.91 | 0.91 | 0.03 | 11 |
| movement | – | 0.00 | – | 0.00 | 10 |
| orientation | 1.00 | 0.90 | 0.95 | 0.00 | 10 |
| macro F1 | | | 0.88 | | |

Correct examples flagged on ≥1 component: 0.00 (n=6)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| handshape_only | 10 | 0.50 | 0.00 | 0.00 | 0.00 | 0.50 |
| location_only | 6 | 0.00 | 0.83 | 0.00 | 0.00 | 0.17 |
| movement_only | 10 | 0.00 | 0.10 | 0.00 | 0.00 | 0.90 |
| orientation_only | 6 | 0.00 | 0.00 | 0.00 | 0.83 | 0.17 |
| multiple | 6 | 0.67 | 0.83 | 0.00 | 0.67 | 0.00 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S4 (n=22): 0.00 / 0.02 / 0.56
- S5 (n=22): 0.00 / 0.00 / 0.38

Abstention rate (baseline): handshape 0.00, location 0.00, movement 0.00, orientation 0.00

## session_min — unambiguous only (n=32)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 1.00 | 0.36 | 0.53 | 0.00 | 14 |
| location | 1.00 | 0.75 | 0.86 | 0.00 | 8 |
| movement | – | 0.00 | – | 0.00 | 1 |
| orientation | 1.00 | 0.50 | 0.67 | 0.00 | 10 |
| macro F1 | | | 0.68 | | |

Correct examples flagged on ≥1 component: 0.00 (n=6)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| handshape_only | 10 | 0.30 | 0.00 | 0.00 | 0.00 | 0.70 |
| location_only | 3 | 0.00 | 0.33 | 0.00 | 0.00 | 0.67 |
| movement_only | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| orientation_only | 6 | 0.00 | 0.00 | 0.00 | 0.33 | 0.67 |
| multiple | 6 | 0.33 | 0.83 | 0.00 | 0.50 | 0.17 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S4 (n=16): 0.00 / 0.00 / 0.40
- S5 (n=16): 0.00 / 0.00 / 0.20

Detection rate by severity (1 mild, 2 moderate, 3 severe):

- handshape: severity_2: 0.27 (n=11), severity_3: 0.67 (n=3); Spearman(severity, percentile) = 0.30
- location: severity_2: 0.33 (n=3), severity_3: 1.00 (n=5); Spearman(severity, percentile) = nan
- movement: severity_2: 0.00 (n=1)
- orientation: severity_2: 0.38 (n=8), severity_3: 1.00 (n=2); Spearman(severity, percentile) = 0.70

## session_min — all (n=44)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 1.00 | 0.36 | 0.53 | 0.00 | 14 |
| location | 1.00 | 0.64 | 0.78 | 0.00 | 11 |
| movement | – | 0.00 | – | 0.00 | 10 |
| orientation | 1.00 | 0.50 | 0.67 | 0.00 | 10 |
| macro F1 | | | 0.66 | | |

Correct examples flagged on ≥1 component: 0.00 (n=6)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| handshape_only | 10 | 0.30 | 0.00 | 0.00 | 0.00 | 0.70 |
| location_only | 6 | 0.00 | 0.33 | 0.00 | 0.00 | 0.67 |
| movement_only | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| orientation_only | 6 | 0.00 | 0.00 | 0.00 | 0.33 | 0.67 |
| multiple | 6 | 0.33 | 0.83 | 0.00 | 0.50 | 0.17 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S4 (n=22): 0.00 / 0.00 / 0.31
- S5 (n=22): 0.00 / 0.00 / 0.12

Abstention rate (session_min): handshape 0.00, location 0.00, movement 0.00, orientation 0.00

