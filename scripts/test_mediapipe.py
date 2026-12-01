import cv2
import mediapipe as mp
import torch
import numpy as np

print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

print("MediaPipe Tasks API: Working!")
# print("All imports successful!")