# Direction-hint validation (fold 5 validation session S1; synthetic errors)

Gates: agreement >= 0.8, wrong-direction <= 0.1, >= 20 emitted hints (display condition = TCN flags the component). Analysis only; no hint enabled.

| hint type | emitted | correct | wrong | unverifiable | agreement [95% CI] | wrong rate [95% CI] | gate |
|---|---|---|---|---|---|---|---|
| finger_spread:closer together | 14 | 14 | 0 | 0 | 1.00 [0.785, 1.0] | 0.00 [0.0, 0.215] | insufficient data |
| finger_spread:more spread | 158 | 151 | 0 | 7 | 0.96 [0.911, 0.978] | 0.00 [-0.0, 0.024] | PASS |
| fingers_point_more | 90 | 41 | 34 | 15 | 0.46 [0.357, 0.558] | 0.38 [0.285, 0.481] | fail |
| flex_index:more bent | 275 | 257 | 3 | 15 | 0.94 [0.899, 0.958] | 0.01 [0.004, 0.032] | PASS |
| flex_index:straighter | 55 | 55 | 0 | 0 | 1.00 [0.935, 1.0] | 0.00 [0.0, 0.065] | PASS |
| flex_middle:more bent | 130 | 130 | 0 | 0 | 1.00 [0.971, 1.0] | 0.00 [0.0, 0.029] | PASS |
| flex_middle:straighter | 21 | 21 | 0 | 0 | 1.00 [0.845, 1.0] | 0.00 [0.0, 0.155] | PASS |
| flex_pinky:more bent | 137 | 131 | 0 | 6 | 0.96 [0.908, 0.98] | 0.00 [0.0, 0.027] | PASS |
| flex_pinky:straighter | 28 | 28 | 0 | 0 | 1.00 [0.879, 1.0] | 0.00 [0.0, 0.121] | PASS |
| flex_ring:more bent | 128 | 128 | 0 | 0 | 1.00 [0.971, 1.0] | 0.00 [0.0, 0.029] | PASS |
| flex_ring:straighter | 35 | 35 | 0 | 0 | 1.00 [0.901, 1.0] | 0.00 [0.0, 0.099] | PASS |
| flex_thumb:more bent | 174 | 121 | 0 | 53 | 0.69 [0.623, 0.759] | 0.00 [0.0, 0.022] | fail |
| palm_faces_more | 200 | 156 | 44 | 0 | 0.78 [0.718, 0.832] | 0.22 [0.168, 0.282] | fail |
| thumb_index_gap:closer to index | 10 | 7 | 0 | 3 | 0.70 [0.397, 0.892] | 0.00 [-0.0, 0.278] | insufficient data |
| thumb_index_gap:further from index | 12 | 12 | 0 | 0 | 1.00 [0.757, 1.0] | 0.00 [0.0, 0.243] | insufficient data |

Unconditional (all clear samples):

| hint type | emitted | agreement | wrong rate |
|---|---|---|---|
| finger_spread:closer together | 14 | 1.00 | 0.00 |
| finger_spread:more spread | 163 | 0.96 | 0.00 |
| fingers_point_more | 90 | 0.46 | 0.38 |
| flex_index:more bent | 278 | 0.92 | 0.02 |
| flex_index:straighter | 61 | 1.00 | 0.00 |
| flex_middle:more bent | 130 | 1.00 | 0.00 |
| flex_middle:straighter | 22 | 1.00 | 0.00 |
| flex_pinky:more bent | 139 | 0.96 | 0.00 |
| flex_pinky:straighter | 35 | 1.00 | 0.00 |
| flex_ring:more bent | 128 | 1.00 | 0.00 |
| flex_ring:straighter | 40 | 1.00 | 0.00 |
| flex_thumb:more bent | 187 | 0.65 | 0.00 |
| palm_faces_more | 200 | 0.78 | 0.22 |
| thumb_index_gap:closer to index | 16 | 0.81 | 0.00 |
| thumb_index_gap:further from index | 17 | 1.00 | 0.00 |

Exclusions: {'ambiguous: no hint produced': 122, 'clear: no hint produced': 114}

Hints on correct samples: {"real | dominant": {"samples": 36, "hints": {"flex_thumb:more bent": 6, "flex_index:more bent": 4, "fingers_point_more": 4, "thumb_index_gap:closer to index": 2}}, "real | nondominant": {"samples": 12, "hints": {"finger_spread:more spread": 1, "thumb_index_gap:further from index": 1, "flex_index:more bent": 2, "flex_pinky:more bent": 1}}, "timewarp | dominant": {"samples": 72, "hints": {"flex_thumb:more bent": 8, "flex_index:more bent": 8, "flex_ring:more bent": 1, "fingers_point_more": 7, "thumb_index_gap:closer to index": 3, "flex_pinky:more bent": 1}}, "timewarp | nondominant": {"samples": 24, "hints": {"finger_spread:more spread": 2, "thumb_index_gap:further from index": 2, "flex_index:more bent": 4, "flex_pinky:more bent": 2}}}

TCN error-type cross-check (secondary, not independent): {"finger_spread:closer together": {"inconsistent": 14}, "finger_spread:more spread": {"inconsistent": 114, "consistent": 44}, "fingers_point_more": {"consistent": 90}, "flex_index:more bent": {"consistent": 272, "inconsistent": 3}, "flex_index:straighter": {"consistent": 55}, "flex_middle:more bent": {"consistent": 130}, "flex_middle:straighter": {"consistent": 21}, "flex_pinky:more bent": {"consistent": 130, "inconsistent": 7}, "flex_pinky:straighter": {"consistent": 28}, "flex_ring:more bent": {"consistent": 126, "inconsistent": 2}, "flex_ring:straighter": {"consistent": 35}, "flex_thumb:more bent": {"consistent": 157, "inconsistent": 17}, "palm_faces_more": {"consistent": 200}, "thumb_index_gap:closer to index": {"inconsistent": 7, "consistent": 3}, "thumb_index_gap:further from index": {"inconsistent": 12}}
