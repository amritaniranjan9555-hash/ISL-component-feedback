# Feedback prototype validation (20261113_013358)

Existing outputs unchanged (raw landmarks, features, reference bank hashes): **True**

## Known 'Thank you' (leave-one-out)
Input: `preprocessed/Greetings/55. Thank you/MVI_9986.mp4` → `feedback_outputs/validation_20261113_013358/known_thank_you`  
Reproducible: **True** · consistency errors: **0** · landmarks identical to stored: **True** · converted: False

**right** (primary, 18 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | within | 0.835 | 63 | Your handshape is similar to the references, with small differences. |
| location | assessed | close | 0.120 | 37 | Your hand location is close to the references. |
| movement | assessed | close | 0.077 | 16 | Your movement is close to the references. |
| orientation | assessed | close | 17.232 | 21 | Your palm orientation is close to the references. |

**left** (secondary, 16 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | close | 0.621 | 12 | Your handshape is close to the references. |
| location | assessed | close | 0.125 | 41 | Your hand location is close to the references. |
| movement | assessed | close | 0.082 | 18 | Your movement is close to the references. |
| orientation | assessed | close | 17.384 | 12 | Your palm orientation is close to the references. |

## Known 'Thank you', other session (leave-one-out)
Input: `preprocessed/Greetings/55. Thank you/MVI_0058.mp4` → `feedback_outputs/validation_20261113_013358/known_thank_you_2`  
Reproducible: **True** · consistency errors: **0** · landmarks identical to stored: **True** · converted: False

**right** (primary, 18 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | close | 0.689 | 16 | Your handshape is close to the references. |
| location | assessed | within | 0.129 | 58 | Your hand location is similar to the references, with small differences. |
| movement | assessed | within | 0.128 | 79 | Your movement is similar to the references, with small differences. |
| orientation | assessed | within | 20.562 | 58 | Your palm orientation is similar to the references, with small differences. |

**left** (secondary, 16 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | close | 0.659 | 29 | Your handshape is close to the references. |
| location | assessed | close | 0.118 | 35 | Your hand location is close to the references. |
| movement | assessed | close | 0.106 | 53 | Your movement is close to the references. |
| orientation | assessed | close | 22.001 | 53 | Your palm orientation is close to the references. |

## Different sign: Alright
Input: `preprocessed/Greetings/50. Alright/MVI_0037.mp4` → `feedback_outputs/validation_20261113_013358/other_sign_alright`  
Reproducible: **True** · consistency errors: **0** · landmarks identical to stored: **True** · converted: False

**right** (primary, 19 refs, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | outside | 1.597 | 100 | Your handshape differs from the reference handshape. — Your pinky finger is more bent than in the references; try straightening it a little. / Your ring finger is more bent than in the references; try straightening it a little. |
| location | assessed | within | 0.174 | 74 | Your hand location is similar to the references, with small differences. |
| movement | assessed | within | 0.126 | 74 | Your movement is similar to the references, with small differences. |
| orientation | assessed | outside | 46.433 | 100 | Your palm orientation may need adjustment. — In the references the palm mostly faces towards you and upwards; in your attempt it faces more to your left and towards you. |

**left** (secondary, 17 refs, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | outside | 1.757 | 100 | Your handshape differs from the reference handshape. — Your pinky finger is more bent than in the references; try straightening it a little. / Your ring finger is more bent than in the references; try straightening it a little. |
| location | assessed | within | 0.178 | 82 | Your hand location is similar to the references, with small differences. |
| movement | assessed | within | 0.120 | 59 | Your movement is similar to the references, with small differences. |
| orientation | assessed | within | 34.195 | 94 | Your palm orientation is similar to the references, with small differences. |

## Different sign: Hello
Input: `preprocessed/Greetings/48. Hello/MVI_0029.mp4` → `feedback_outputs/validation_20261113_013358/other_sign_hello`  
Reproducible: **True** · consistency errors: **0** · landmarks identical to stored: **True** · converted: False

**right** (primary, 19 refs, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | within | 1.050 | 84 | Your handshape is similar to the references, with small differences. |
| location | assessed | outside | 0.553 | 100 | Your hand location differs from the references. — Your hand is further to your right than in the references; move it slightly to your left. |
| movement | assessed | outside | 0.227 | 100 | Your movement differs from the references. — Your movement is larger than in the references; try a smaller, more controlled movement. / Your hand travels further up and down than in the references. |
| orientation | assessed | outside | 73.752 | 100 | Your palm orientation may need adjustment. — In the references the palm mostly faces towards you and upwards; in your attempt it faces more to your left and downwards. / In the references the fingers mostly point upwards and away from you (forwards); yours point more upwards. |

**left** (secondary, 17 refs, coverage 0.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | unavailable | – | – | – | Handshape was not assessed: distance available for only 0 of 17 references (need 9); too few valid frames. |
| location | unavailable | – | – | – | Hand location was not assessed: distance available for only 0 of 17 references (need 9); too few valid frames. |
| movement | unavailable | – | – | – | Movement was not assessed: distance available for only 0 of 17 references (need 9); too few valid frames. |
| orientation | unavailable | – | – | – | Palm orientation was not assessed: distance available for only 0 of 17 references (need 9); too few valid frames. |

Notes: Most reference signers use both hands for this sign. Your left hand stayed down (resting) during the recording.

## One component unavailable (orientation)
Input: `preprocessed/Greetings/50. Alright/MVI_9965.mp4` → `feedback_outputs/validation_20261113_013358/component_unavailable`  
Reproducible: **True** · consistency errors: **0** · landmarks identical to stored: **True** · converted: False

**right** (primary, 19 refs, coverage 0.81)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | outside | 1.796 | 100 | Your handshape differs from the reference handshape. — Your pinky finger is more bent than in the references; try straightening it a little. / Your ring finger is more bent than in the references; try straightening it a little. |
| location | assessed | within | 0.166 | 74 | Your hand location is similar to the references, with small differences. |
| movement | assessed | within | 0.128 | 79 | Your movement is similar to the references, with small differences. — You signed more slowly than the reference signers. |
| orientation | unavailable | – | – | – | Palm orientation was not assessed: distance available for only 0 of 19 references (need 10); too few valid frames. |

**left** (secondary, 17 refs, coverage 0.80)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | outside | 1.601 | 94 | Your handshape differs from the reference handshape. — Your pinky finger is more bent than in the references; try straightening it a little. / Your ring finger is more bent than in the references; try straightening it a little. |
| location | assessed | within | 0.164 | 65 | Your hand location is similar to the references, with small differences. |
| movement | assessed | close | 0.094 | 47 | Your movement is close to the references. |
| orientation | assessed | within | 34.802 | 94 | Your palm orientation is similar to the references, with small differences. — In the references the palm mostly faces towards you and to your right; in your attempt it faces more to your right. |

## Missing hand landmarks (excluded low-quality 'Thank you')
Input: `preprocessed/Greetings/55. Thank you/MVI_0112.mp4` → `feedback_outputs/validation_20261113_013358/missing_hand_landmarks`  
Reproducible: **True** · consistency errors: **0** · landmarks identical to stored: **True** · converted: False

**right** (primary, 19 refs, coverage 0.44)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | unreliable | within | 0.931 | 79 | Handshape was not assessed: attempt's right hand: active-range coverage 0.44 < 0.5. |
| location | unreliable | outside | 0.336 | 100 | Hand location was not assessed: attempt's right hand: active-range coverage 0.44 < 0.5. |
| movement | unreliable | outside | 0.249 | 100 | Movement was not assessed: attempt's right hand: active-range coverage 0.44 < 0.5. |
| orientation | unreliable | close | 20.313 | 42 | Palm orientation was not assessed: attempt's right hand: active-range coverage 0.44 < 0.5. |

**left** (secondary, 17 refs, coverage 0.04)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | unavailable | – | – | – | Handshape was not assessed: distance available for only 0 of 17 references (need 9); too few valid frames. |
| location | unavailable | – | – | – | Hand location was not assessed: distance available for only 0 of 17 references (need 9); too few valid frames. |
| movement | unavailable | – | – | – | Movement was not assessed: distance available for only 0 of 17 references (need 9); too few valid frames. |
| orientation | unavailable | – | – | – | Palm orientation was not assessed: distance available for only 0 of 17 references (need 9); too few valid frames. |

Notes: Your right hand was detected in only 44% of the signing, so its results are not reliable. Make sure the hand stays clearly visible (good light, not too fast, inside the camera frame). Your left hand was detected in only 4% of the signing, so its results are not reliable. Make sure the hand stays clearly visible (good light, not too fast, inside the camera frame).

## Original 1080p/25fps .MOV, converted (webcam-style path)
Input: `extracted/Greetings/55. Thank you/MVI_9986.MOV` → `feedback_outputs/validation_20261113_013358/original_mov_9986`  
Reproducible: **True** · consistency errors: **0** · converted: True

**right** (primary, 18 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | within | 0.852 | 63 | Your handshape is similar to the references, with small differences. |
| location | assessed | close | 0.117 | 26 | Your hand location is close to the references. |
| movement | assessed | within | 0.088 | 58 | Your movement is similar to the references, with small differences. |
| orientation | assessed | within | 22.122 | 58 | Your palm orientation is similar to the references, with small differences. |

**left** (secondary, 16 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | within | 0.752 | 53 | Your handshape is similar to the references, with small differences. |
| location | assessed | close | 0.122 | 35 | Your hand location is close to the references. |
| movement | assessed | close | 0.087 | 24 | Your movement is close to the references. |
| orientation | assessed | within | 23.783 | 59 | Your palm orientation is similar to the references, with small differences. |

## Original .MOV, converted
Input: `extracted/Greetings/55. Thank you/MVI_0060.MOV` → `feedback_outputs/validation_20261113_013358/original_mov_0060`  
Reproducible: **True** · consistency errors: **0** · converted: True

**right** (primary, 18 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | within | 0.823 | 58 | Your handshape is similar to the references, with small differences. |
| location | assessed | close | 0.112 | 16 | Your hand location is close to the references. |
| movement | assessed | within | 0.095 | 58 | Your movement is similar to the references, with small differences. |
| orientation | assessed | within | 21.084 | 58 | Your palm orientation is similar to the references, with small differences. |

**left** (secondary, 16 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | close | 0.681 | 35 | Your handshape is close to the references. |
| location | assessed | close | 0.118 | 35 | Your hand location is close to the references. |
| movement | assessed | close | 0.078 | 6 | Your movement is close to the references. |
| orientation | assessed | close | 19.269 | 12 | Your palm orientation is close to the references. |

## Original .MOV, converted
Input: `extracted/Greetings/55. Thank you/MVI_9949.MOV` → `feedback_outputs/validation_20261113_013358/original_mov_9949`  
Reproducible: **True** · consistency errors: **0** · converted: True

**right** (primary, 18 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | close | 0.786 | 37 | Your handshape is close to the references. |
| location | assessed | close | 0.122 | 47 | Your hand location is close to the references. |
| movement | assessed | close | 0.073 | 0 | Your movement is close to the references. |
| orientation | assessed | within | 24.333 | 68 | Your palm orientation is similar to the references, with small differences. — In the references the fingers mostly point away from you (forwards) and upwards; yours point more upwards. |

**left** (secondary, 16 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | close | 0.693 | 47 | Your handshape is close to the references. |
| location | assessed | close | 0.097 | 0 | Your hand location is close to the references. |
| movement | assessed | close | 0.092 | 47 | Your movement is close to the references. |
| orientation | assessed | within | 26.664 | 71 | Your palm orientation is similar to the references, with small differences. |

## Simulated webcam capture (record_webcam reading a video file)
Input: `preprocessed/Greetings/55. Thank you/MVI_9986.mp4` → `feedback_outputs/validation_20261113_013358/simulated_webcam`  
Reproducible: **True** · consistency errors: **0** · converted: False

**right** (primary, 18 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | within | 0.822 | 58 | Your handshape is similar to the references, with small differences. |
| location | assessed | close | 0.119 | 32 | Your hand location is close to the references. |
| movement | assessed | close | 0.079 | 21 | Your movement is close to the references. |
| orientation | assessed | close | 19.569 | 37 | Your palm orientation is close to the references. |

**left** (secondary, 16 refs, self excluded, coverage 1.00)

| component | status | band | distance | ref pct | feedback |
|---|---|---|---|---|---|
| handshape | assessed | close | 0.612 | 6 | Your handshape is close to the references. |
| location | assessed | within | 0.133 | 53 | Your hand location is similar to the references, with small differences. |
| movement | assessed | close | 0.094 | 47 | Your movement is close to the references. |
| orientation | assessed | close | 16.679 | 0 | Your palm orientation is close to the references. |

## Converted original .MOV vs ffmpeg-preprocessed version (same recording)

- MVI_9986: same status+band in 4/8 hand-components; right/movement: within vs close, right/orientation: within vs close, left/handshape: within vs close, left/orientation: within vs close
- MVI_0060: same status+band in 7/8 hand-components; right/orientation: within vs close
- MVI_9949: same status+band in 4/8 hand-components; right/handshape: close vs within, right/movement: close vs within, right/orientation: within vs close, left/movement: close vs within
