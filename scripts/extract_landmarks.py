import cv2
import numpy as np
import mediapipe as mp
import os
import sys

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

video_path = sys.argv[1]

pose_model = "models/pose_landmarker_full.task"
hand_model = "models/hand_landmarker.task"

base_pose = python.BaseOptions(model_asset_path=pose_model)
pose_options = vision.PoseLandmarkerOptions(
    base_options=base_pose,
    running_mode=vision.RunningMode.VIDEO
)

base_hand = python.BaseOptions(model_asset_path=hand_model)
hand_options = vision.HandLandmarkerOptions(
    base_options=base_hand,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

pose_data = []
left_hand_data = []
right_hand_data = []
timestamps = []

pose_present = []
left_present = []
right_present = []

with vision.PoseLandmarker.create_from_options(pose_options) as pose_detector, \
     vision.HandLandmarker.create_from_options(hand_options) as hand_detector:

    frame_no = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp_ms = int(frame_no * 1000 / fps)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        pose_result = pose_detector.detect_for_video(
            mp_image, timestamp_ms
        )

        hand_result = hand_detector.detect_for_video(
            mp_image, timestamp_ms
        )

        # Body landmarks: x, y, z, visibility
        pose = np.zeros((33, 4), dtype=np.float32)

        if pose_result.pose_landmarks:
            for i, landmark in enumerate(pose_result.pose_landmarks[0]):
                pose[i] = [
                    landmark.x,
                    landmark.y,
                    landmark.z,
                    landmark.visibility
                ]
            pose_present.append(1)
        else:
            pose_present.append(0)

        # Hand landmarks: x, y, z
        left_hand = np.zeros((21, 3), dtype=np.float32)
        right_hand = np.zeros((21, 3), dtype=np.float32)

        left_found = 0
        right_found = 0

        for landmarks, handedness in zip(
            hand_result.hand_landmarks,
            hand_result.handedness
        ):
            label = handedness[0].category_name

            hand_array = np.array(
                [[lm.x, lm.y, lm.z] for lm in landmarks],
                dtype=np.float32
            )

            if label == "Left":
                left_hand = hand_array
                left_found = 1
            elif label == "Right":
                right_hand = hand_array
                right_found = 1

        left_present.append(left_found)
        right_present.append(right_found)

        pose_data.append(pose)
        left_hand_data.append(left_hand)
        right_hand_data.append(right_hand)
        timestamps.append(timestamp_ms)

        frame_no += 1

        if frame_no % 10 == 0:
            print(f"Processed {frame_no}/{total_frames} frames")

cap.release()

output_dir = "landmarks"
os.makedirs(output_dir, exist_ok=True)

filename = os.path.splitext(os.path.basename(video_path))[0]
output_path = os.path.join(output_dir, filename + "_landmarks.npz")

np.savez_compressed(
    output_path,
    pose=np.array(pose_data),
    left_hand=np.array(left_hand_data),
    right_hand=np.array(right_hand_data),
    pose_present=np.array(pose_present),
    left_present=np.array(left_present),
    right_present=np.array(right_present),
    timestamps=np.array(timestamps),
    fps=fps
)

print("\nLandmark extraction completed!")
print("Frames:", frame_no)
print("Pose shape:", np.array(pose_data).shape)
print("Left hand shape:", np.array(left_hand_data).shape)
print("Right hand shape:", np.array(right_hand_data).shape)
print("Output:", output_path)
