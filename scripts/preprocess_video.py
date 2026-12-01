import cv2
import os

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
video_path = str(ROOT / "extracted/Greetings/55. Thank you/MVI_0060.MOV")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Original FPS:", fps)
print("Total frames:", total_frames)

target_fps = 15
frame_interval = fps / target_fps

output_dir = str(ROOT / "processed")
os.makedirs(output_dir, exist_ok=True)

frame_number = 0
saved_frames = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if frame_number % round(frame_interval) == 0:
        height, width = frame.shape[:2]

        scale = 640 / max(height, width)
        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = cv2.resize(frame, (new_width, new_height))

        output_path = os.path.join(
            output_dir, f"frame_{saved_frames:03d}.jpg"
        )

        cv2.imwrite(output_path, resized)
        saved_frames += 1

    frame_number += 1

cap.release()

print("Processed frames:", saved_frames)
print("Output directory:", output_dir)