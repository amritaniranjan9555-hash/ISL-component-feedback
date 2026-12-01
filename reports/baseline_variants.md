# Baseline weaknesses — experiments (Thank you, right hand)

EXPERIMENTAL. The feedback prototype's scoring is unchanged.

## 1. Valid variants (reference leave-one-out flags; other-sign outside rate)

| component | refs flagged: baseline | refs flagged: session_min | other signs outside: baseline | session_min |
|---|---|---|---|---|
| handshape | 3 (MVI_0062, MVI_0063, MVI_0111) | 2 (MVI_0062, MVI_0111) | 0.89 | 0.68 |
| location | 3 (MVI_0061, MVI_0062, MVI_0063) | 2 (MVI_0061, MVI_0063) | 0.73 | 0.57 |
| movement | 4 (MVI_0061, MVI_0062, MVI_0063, MVI_0111) | 4 (MVI_0061, MVI_0062, MVI_0063, MVI_0111) | 0.47 | 0.37 |
| orientation | 2 (MVI_0062, MVI_0063) | 5 (MVI_0006, MVI_0061, MVI_0062, MVI_0063, MVI_9984) | 0.95 | 0.94 |
| movement_core | 3 (MVI_0061, MVI_0062, MVI_0063) | 3 (MVI_0061, MVI_0062, MVI_0063) | 0.15 | 0.16 |

## 2. Same-sign vs other-sign separation (AUC; cross-session references only)

| measure | AUC (median to refs) | AUC (session-min) |
|---|---|---|
| movement | 0.839 | 0.827 |
| movement_core | 0.614 | 0.563 |
| handshape | 0.957 | 0.941 |
| location | 0.953 | 0.939 |
| orientation | 0.984 | 0.969 |

Wrist depth range inside the lexical core: median 0.16 shoulder widths vs image-plane extent 0.44 sw (depth is not part of the current movement features).

## 3. close/within stability (converted original vs ffmpeg path, assessed hand-components)

- 3 bands agree: 15/24; 2 bands (close+within merged vs outside) agree: 24/24
- flip MVI_9986 right/movement: 0.088 vs 0.077; distance from the 'typical' boundary = [0.14, 0.15] IQR
- flip MVI_9986 right/orientation: 22.122 vs 17.232; distance from the 'typical' boundary = [0.27, 0.53] IQR
- flip MVI_9986 left/handshape: 0.752 vs 0.621; distance from the 'typical' boundary = [0.12, 0.38] IQR
- flip MVI_9986 left/orientation: 23.783 vs 17.384; distance from the 'typical' boundary = [0.31, 0.79] IQR
- flip MVI_0060 right/orientation: 21.084 vs 18.580; distance from the 'typical' boundary = [0.1, 0.31] IQR
- flip MVI_9949 right/handshape: 0.786 vs 0.821; distance from the 'typical' boundary = [0.19, 0.07] IQR
- flip MVI_9949 right/movement: 0.073 vs 0.084; distance from the 'typical' boundary = [0.24, 0.03] IQR
- flip MVI_9949 right/orientation: 24.333 vs 20.304; distance from the 'typical' boundary = [0.64, 0.03] IQR
- flip MVI_9949 left/movement: 0.092 vs 0.106; distance from the 'typical' boundary = [0.22, 0.0] IQR
