"""ISL reference-based sign feedback pipeline (landmarks -> cleaning -> features
-> segmentation -> DTW). Pure NumPy/SciPy; MediaPipe/OpenCV are only needed for
landmark extraction (scripts/batch_extract_landmarks.py)."""
