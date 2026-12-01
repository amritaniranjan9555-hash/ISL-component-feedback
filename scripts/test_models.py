from mediapipe.tasks import python
from mediapipe.tasks.python import vision

PROJECT = str(__import__("pathlib").Path(__file__).resolve().parent.parent)

print("Loading PoseLandmarker...")

pose = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=f"{PROJECT}/models/pose_landmarker_full.task"
        )
    )
)

print("Pose model loaded successfully!")

pose.close()

print("Loading HandLandmarker...")

hand = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=f"{PROJECT}/models/hand_landmarker.task"
        )
    )
)

print("Hand model loaded successfully!")

hand.close()

print("Both models loaded successfully!")