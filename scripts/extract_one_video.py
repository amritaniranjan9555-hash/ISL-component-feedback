import os
import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = str(__import__("pathlib").Path(__file__).resolve().parent.parent)

VIDEO_PATH = os.path.join(
    PROJECT_DIR,
    "extracted/Greetings/55. Thank you/MVI_0060.MOV"
)

POSE_MODEL_PATH = os.path.join(
    PROJECT_DIR, "models/pose_landmarker_full.task"
)

HAND_MODEL_PATH = os.path.join(
    PROJECT_DIR, "models/hand_landmarker.task"
)

OUTPUT_PATH = os.path.join(
    PROJECT_DIR, "landmarks/test_video.npz"
)

TARGET_FPS = 15
MAX_DIM = 640


# --------------------------------------------------
# 2. MAIN FUNCTION
# --------------------------------------------------

def main():

    # Check whether required files exist
    for path in [VIDEO_PATH, POSE_MODEL_PATH, HAND_MODEL_PATH]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

    # Initialize resources
    cap = None
    pose_landmarker = None
    hand_landmarker = None

    timestamps = []
    pose_landmarks = []
    hand_landmarks = []
    hand_handedness = []
    handedness_scores = []
    hand_detection_mask = []

    missing_hand_frames = 0

    try:

        # --------------------------------------------------
        # 3. INITIALIZE MEDIAPIPE MODELS
        # --------------------------------------------------

        pose_options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=POSE_MODEL_PATH
            ),
            running_mode=vision.RunningMode.VIDEO
        )

        pose_landmarker = vision.PoseLandmarker.create_from_options(
            pose_options
        )

        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=HAND_MODEL_PATH
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2
        )

        hand_landmarker = vision.HandLandmarker.create_from_options(
            hand_options
        )

        # --------------------------------------------------
        # 4. OPEN VIDEO
        # --------------------------------------------------

        cap = cv2.VideoCapture(VIDEO_PATH)

        if not cap.isOpened():
            raise RuntimeError("Could not open video.")

        original_fps = cap.get(cv2.CAP_PROP_FPS)

        if original_fps <= 0:
            raise ValueError("Invalid video FPS.")

        frame_idx = 0
        next_sample_time = 0.0

        print(f"Original FPS: {original_fps}")
        print("Starting landmark extraction...")

        # --------------------------------------------------
        # 5. READ AND SAMPLE VIDEO FRAMES
        # --------------------------------------------------

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            timestamp = int((frame_idx / original_fps) * 1000)

            frame_idx += 1

            # Sample at approximately 15 FPS
            if timestamp < next_sample_time:
                continue

            next_sample_time += 1000 / TARGET_FPS

            # Resize while preserving aspect ratio
            height, width = frame.shape[:2]

            scale = min(MAX_DIM / width, MAX_DIM / height)

            new_width = int(width * scale)
            new_height = int(height * scale)

            resized_frame = cv2.resize(
                frame,
                (new_width, new_height)
            )

            # OpenCV uses BGR; MediaPipe expects RGB
            rgb_frame = cv2.cvtColor(
                resized_frame,
                cv2.COLOR_BGR2RGB
            )

            rgb_frame = np.ascontiguousarray(rgb_frame)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # --------------------------------------------------
            # 6. EXTRACT POSE LANDMARKS
            # --------------------------------------------------

            pose_result = pose_landmarker.detect_for_video(
                mp_image, timestamp
            )

            if pose_result.pose_landmarks:

                # We are detecting one person
                person_landmarks = pose_result.pose_landmarks[0]

                pose_frame = np.array([
                    [
                        getattr(lm, "x", np.nan),
                        getattr(lm, "y", np.nan),
                        getattr(lm, "z", np.nan),
                        getattr(lm, "visibility", np.nan),
                        getattr(lm, "presence", np.nan)
                    ]
                    for lm in person_landmarks
                ])

            else:

                pose_frame = np.full((33, 5), np.nan)

            pose_landmarks.append(pose_frame)

            # --------------------------------------------------
            # 7. EXTRACT HAND LANDMARKS
            # --------------------------------------------------

            hand_frame = np.full((2, 21, 3), np.nan)

            hand_mask = [0, 0]
            hand_labels = ["", ""]
            hand_scores = [0.0, 0.0]

            hand_result = hand_landmarker.detect_for_video(
                mp_image, timestamp
            )

            for i, hand in enumerate(hand_result.hand_landmarks[:2]):

                hand_frame[i] = np.array([
                    [lm.x, lm.y, lm.z]
                    for lm in hand
                ])

                hand_mask[i] = 1

                if i < len(hand_result.handedness):

                    category = hand_result.handedness[i][0]

                    hand_labels[i] = category.category_name
                    hand_scores[i] = category.score

            if sum(hand_mask) == 0:
                missing_hand_frames += 1

            hand_landmarks.append(hand_frame)
            hand_detection_mask.append(hand_mask)
            hand_handedness.append(hand_labels)
            handedness_scores.append(hand_scores)

            timestamps.append(timestamp)

        # --------------------------------------------------
        # 8. RELEASE RESOURCES
        # --------------------------------------------------

    finally:

        if cap is not None:
            cap.release()

        if pose_landmarker is not None:
            pose_landmarker.close()

        if hand_landmarker is not None:
            hand_landmarker.close()

    # --------------------------------------------------
    # 9. SAVE RESULTS
    # --------------------------------------------------

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        timestamps=np.array(timestamps),
        pose_landmarks=np.array(pose_landmarks),
        hand_landmarks=np.array(hand_landmarks),
        hand_handedness=np.array(hand_handedness),
        handedness_scores=np.array(handedness_scores),
        hand_detection_mask=np.array(hand_detection_mask)
    )

    # --------------------------------------------------
    # 10. PRINT SUMMARY
    # --------------------------------------------------

    print("\nExtraction completed!")

    print("Saved to:", OUTPUT_PATH)

    print("Sampled frames:", len(timestamps))

    print(
        "Pose shape:",
        np.array(pose_landmarks).shape
    )

    print(
        "Hand shape:",
        np.array(hand_landmarks).shape
    )

    print(
        "Hand detection mask shape:",
        np.array(hand_detection_mask).shape
    )

    print(
        "Frames with no detected hands:",
        missing_hand_frames
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"An error occurred: {e}")