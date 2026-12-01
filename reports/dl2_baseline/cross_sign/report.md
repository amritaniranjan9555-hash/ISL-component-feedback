# Rule-based component baseline on synthetic errors (combined)

1794 synthetic attempts (1231 unambiguous), leave-one-session-out. **Synthetic data; not learner accuracy.** A component is predicted as an error when its band is `outside` and its status is `assessed`.

## baseline — unambiguous only (n=1231)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 0.91 | 0.72 | 0.81 | 0.05 | 501 |
| location | 0.70 | 0.67 | 0.69 | 0.10 | 322 |
| movement | 0.09 | 0.30 | 0.14 | 0.21 | 82 |
| orientation | 0.75 | 0.84 | 0.79 | 0.09 | 296 |
| macro F1 | | | 0.61 | | |

Correct examples flagged on ≥1 component: 0.32 (n=138)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 138 | 0.05 | 0.07 | 0.17 | 0.10 | 0.68 |
| handshape_only | 443 | 0.71 | 0.07 | 0.18 | 0.09 | 0.21 |
| location_only | 258 | 0.04 | 0.66 | 0.30 | 0.09 | 0.25 |
| movement_only | 67 | 0.07 | 0.45 | 0.27 | 0.13 | 0.43 |
| orientation_only | 242 | 0.05 | 0.07 | 0.20 | 0.82 | 0.14 |
| multiple | 83 | 0.57 | 0.60 | 0.31 | 0.63 | 0.01 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S1 (n=192): 0.12 / 0.06 / 0.69
- S2 (n=229): 0.46 / 0.20 / 0.70
- S3 (n=243): 0.38 / 0.12 / 0.69
- S4 (n=214): 0.42 / 0.12 / 0.73
- S5 (n=203): 0.21 / 0.05 / 0.63
- S6 (n=150): 0.33 / 0.20 / 0.75

Detection rate by severity (1 mild, 2 moderate, 3 severe):

- handshape: severity_2: 0.67 (n=236), severity_3: 0.77 (n=265); Spearman(severity, percentile) = 0.10
- location: severity_2: 0.51 (n=141), severity_3: 0.80 (n=181); Spearman(severity, percentile) = 0.25
- movement: severity_2: 0.26 (n=39), severity_3: 0.35 (n=43); Spearman(severity, percentile) = -0.00
- orientation: severity_2: 0.75 (n=135), severity_3: 0.92 (n=161); Spearman(severity, percentile) = 0.16

## baseline — all (n=1794)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 0.88 | 0.70 | 0.78 | 0.04 | 558 |
| location | 0.65 | 0.65 | 0.65 | 0.09 | 384 |
| movement | 0.35 | 0.24 | 0.29 | 0.20 | 560 |
| orientation | 0.72 | 0.78 | 0.75 | 0.09 | 404 |
| macro F1 | | | 0.62 | | |

Correct examples flagged on ≥1 component: 0.32 (n=138)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 138 | 0.05 | 0.07 | 0.17 | 0.10 | 0.68 |
| handshape_only | 460 | 0.69 | 0.07 | 0.17 | 0.09 | 0.22 |
| location_only | 276 | 0.04 | 0.65 | 0.28 | 0.09 | 0.26 |
| movement_only | 460 | 0.04 | 0.14 | 0.21 | 0.10 | 0.64 |
| orientation_only | 276 | 0.04 | 0.07 | 0.17 | 0.78 | 0.19 |
| multiple | 184 | 0.43 | 0.44 | 0.33 | 0.55 | 0.10 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S1 (n=312): 0.12 / 0.04 / 0.49
- S2 (n=312): 0.46 / 0.16 / 0.62
- S3 (n=312): 0.38 / 0.12 / 0.62
- S4 (n=312): 0.42 / 0.13 / 0.54
- S5 (n=312): 0.21 / 0.05 / 0.43
- S6 (n=234): 0.33 / 0.16 / 0.62

Abstention rate (baseline): handshape 0.00, location 0.00, movement 0.00, orientation 0.00

## session_min — unambiguous only (n=1231)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 0.88 | 0.64 | 0.74 | 0.06 | 501 |
| location | 0.67 | 0.58 | 0.62 | 0.10 | 322 |
| movement | 0.14 | 0.32 | 0.19 | 0.14 | 82 |
| orientation | 1.00 | 0.58 | 0.74 | 0.00 | 296 |
| macro F1 | | | 0.57 | | |

Correct examples flagged on ≥1 component: 0.24 (n=138)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 138 | 0.07 | 0.09 | 0.12 | 0.00 | 0.76 |
| handshape_only | 443 | 0.63 | 0.07 | 0.11 | 0.00 | 0.32 |
| location_only | 258 | 0.05 | 0.59 | 0.21 | 0.00 | 0.35 |
| movement_only | 67 | 0.01 | 0.43 | 0.30 | 0.00 | 0.49 |
| orientation_only | 242 | 0.07 | 0.07 | 0.12 | 0.58 | 0.34 |
| multiple | 83 | 0.52 | 0.49 | 0.23 | 0.40 | 0.10 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S1 (n=192): 0.12 / 0.05 / 0.56
- S2 (n=229): 0.29 / 0.13 / 0.57
- S3 (n=243): 0.38 / 0.10 / 0.62
- S4 (n=214): 0.17 / 0.07 / 0.59
- S5 (n=203): 0.17 / 0.03 / 0.50
- S6 (n=150): 0.33 / 0.08 / 0.67

Detection rate by severity (1 mild, 2 moderate, 3 severe):

- handshape: severity_2: 0.59 (n=236), severity_3: 0.69 (n=265); Spearman(severity, percentile) = 0.12
- location: severity_2: 0.42 (n=141), severity_3: 0.71 (n=181); Spearman(severity, percentile) = 0.32
- movement: severity_2: 0.33 (n=39), severity_3: 0.30 (n=43); Spearman(severity, percentile) = -0.01
- orientation: severity_2: 0.44 (n=135), severity_3: 0.71 (n=161); Spearman(severity, percentile) = 0.28

## session_min — all (n=1794)

| component | precision | recall | F1 | FPR | support |
|---|---|---|---|---|---|
| handshape | 0.82 | 0.63 | 0.71 | 0.06 | 558 |
| location | 0.62 | 0.56 | 0.59 | 0.09 | 384 |
| movement | 0.37 | 0.17 | 0.23 | 0.13 | 560 |
| orientation | 0.99 | 0.54 | 0.70 | 0.00 | 404 |
| macro F1 | | | 0.56 | | |

Correct examples flagged on ≥1 component: 0.24 (n=138)

Flag matrix (rows: true error; cells: fraction flagged per component):

| true \ flagged | n | handshape | location | movement | orientation | none |
|---|---|---|---|---|---|---|
| correct | 138 | 0.07 | 0.09 | 0.12 | 0.00 | 0.76 |
| handshape_only | 460 | 0.61 | 0.07 | 0.11 | 0.00 | 0.33 |
| location_only | 276 | 0.06 | 0.57 | 0.20 | 0.00 | 0.37 |
| movement_only | 460 | 0.07 | 0.13 | 0.15 | 0.00 | 0.73 |
| orientation_only | 276 | 0.07 | 0.07 | 0.11 | 0.54 | 0.38 |
| multiple | 184 | 0.40 | 0.39 | 0.22 | 0.38 | 0.19 |

Per held-out session (correct flagged on ≥1 component / off-target flag rate / single-error recall):

- S1 (n=312): 0.12 / 0.04 / 0.41
- S2 (n=312): 0.29 / 0.11 / 0.49
- S3 (n=312): 0.38 / 0.10 / 0.50
- S4 (n=312): 0.17 / 0.07 / 0.43
- S5 (n=312): 0.17 / 0.04 / 0.32
- S6 (n=234): 0.33 / 0.07 / 0.56

Abstention rate (session_min): handshape 0.00, location 0.00, movement 0.00, orientation 0.00

