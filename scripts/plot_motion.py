import cv2
import numpy as np

scores = np.load("motion_output/motion_features.npy")

width, height = 1000, 500
image = np.ones((height, width, 3), dtype=np.uint8) * 255

# Draw axes
cv2.line(image, (80, 50), (80, 420), (0, 0, 0), 2)
cv2.line(image, (80, 420), (950, 420), (0, 0, 0), 2)

cv2.putText(image, "Motion Analysis Across Frames",
            (250, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 0), 2)

minimum = scores.min()
maximum = scores.max()

if maximum == minimum:
    maximum += 1

points = []

for i, value in enumerate(scores):
    x = 80 + int(i * 870 / max(len(scores) - 1, 1))
    y = 420 - int((value - minimum) / (maximum - minimum) * 320)
    points.append((x, y))

for i in range(len(points) - 1):
    cv2.line(image, points[i], points[i + 1], (255, 0, 0), 2)

cv2.putText(image, "Frame pairs", (450, 465),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

cv2.putText(image, "Motion magnitude", (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

cv2.imwrite("motion_output/motion_graph.jpg", image)

print("Graph saved: motion_output/motion_graph.jpg")
print("Number of motion values:", len(scores))