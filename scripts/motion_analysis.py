import cv2
import numpy as np
import os

input_dir = "processed"
output_dir = "motion_output"

os.makedirs(output_dir, exist_ok=True)

frames = sorted(
    [f for f in os.listdir(input_dir) if f.endswith(".jpg")]
)

previous = None
motion_scores = []

for filename in frames:
    path = os.path.join(input_dir, filename)
    image = cv2.imread(path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if previous is not None:
        flow = cv2.calcOpticalFlowFarneback(
            previous, gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )

        magnitude, angle = cv2.cartToPolar(
            flow[..., 0], flow[..., 1]
        )

        average_motion = np.mean(magnitude)
        motion_scores.append(average_motion)

        visualization = image.copy()

        step = 20
        for y in range(0, gray.shape[0], step):
            for x in range(0, gray.shape[1], step):
                dx, dy = flow[y, x]
                cv2.arrowedLine(
                    visualization,
                    (x, y),
                    (int(x + dx), int(y + dy)),
                    (0, 255, 0), 1
                )

        cv2.imwrite(
            os.path.join(output_dir, filename),
            visualization
        )

    previous = gray

if motion_scores:
    print("Frames analysed:", len(motion_scores))
    print("Average motion:", np.mean(motion_scores))
    print("Maximum motion:", np.max(motion_scores))
    print("Minimum motion:", np.min(motion_scores))

np.save(
    os.path.join(output_dir, "motion_features.npy"),
    np.array(motion_scores)
)

print("Motion analysis completed.")