import cv2
import numpy as np
import os

video_path = "preprocessed/Greetings/55. Thank you/MVI_0062.mp4"
data_path = "landmarks/MVI_0062_landmarks.npz"

data = np.load(data_path)

pose = data["pose"]
left_hand = data["left_hand"]
right_hand = data["right_hand"]

pose_present = data["pose_present"]
left_present = data["left_present"]
right_present = data["right_present"]

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

os.makedirs("landmarks/visualizations", exist_ok=True)

output_path = "landmarks/visualizations/thank_you_landmarks.mp4"

writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

# Connections between the 21 hand landmarks
connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

frame_no = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Draw body landmarks
    if pose_present[frame_no]:
        for point in pose[frame_no]:
            x = int(point[0] * width)
            y = int(point[1] * height)
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

    # Draw left hand
    if left_present[frame_no]:
        points = left_hand[frame_no]

        for a, b in connections:
            p1 = (int(points[a][0] * width),
                  int(points[a][1] * height))
            p2 = (int(points[b][0] * width),
                  int(points[b][1] * height))
            cv2.line(frame, p1, p2, (255, 0, 0), 2)

        for point in points:
            cv2.circle(
                frame,
                (int(point[0] * width), int(point[1] * height)),
                4, (255, 0, 0), -1
            )

    # Draw right hand
    if right_present[frame_no]:
        points = right_hand[frame_no]

        for a, b in connections:
            p1 = (int(points[a][0] * width),
                  int(points[a][1] * height))
            p2 = (int(points[b][0] * width),
                  int(points[b][1] * height))
            cv2.line(frame, p1, p2, (0, 0, 255), 2)

        for point in points:
            cv2.circle(
                frame,
                (int(point[0] * width), int(point[1] * height)),
                4, (0, 0, 255), -1
            )

    cv2.putText(
        frame, f"Frame: {frame_no + 1}",
        (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    writer.write(frame)
    frame_no += 1

cap.release()
writer.release()

print("Visualization saved:", output_path)
print("Frames visualized:", frame_no)
