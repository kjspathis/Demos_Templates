import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import sys
import torch


def load_mediapipe_model(model_path: str, rmode_option: str = 'image') -> vision.FaceLandmarker:
    """ Load MediaPipe face landmark detection model.

    Args:
        model_path (str): Path to the MediaPipe model file.

    Returns:
        detector: MediaPipe face landmark detector.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if rmode_option == 'image':
        mp_mode = vision.RunningMode.IMAGE
    elif rmode_option == 'video':
        mp_mode = vision.RunningMode.VIDEO
    elif rmode_option == 'live_stream':
        mp_mode = vision.RunningMode.LIVE_STREAM
    else:
        raise ValueError(f"Invalid running mode option: {rmode_option}")
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.1,
        min_face_presence_confidence=0.1,
        min_tracking_confidence=0.1,
        running_mode=mp_mode
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    return detector

def run_mediapipe(image: np.ndarray, detector: vision.FaceLandmarker) -> np.ndarray:
    """ Run MediaPipe face landmark detection.

    Args:
        image (np.ndarray): Input image containing a face.
        detector (vision.FaceLandmarker): MediaPipe face landmark detector.

    Returns:
        np.ndarray: Detected face landmarks or None if no face is detected.
    """
    image_np = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # STEP 1: Load the input image.
    image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_np)

    # STEP 2: Detect face landmarks from the input image.
    detection_result = detector.detect(image_mp)

    if len (detection_result.face_landmarks) == 0:
        print('No face detected')
        return None
    
    face_landmarks = detection_result.face_landmarks[0]

    ### previous code for fixed number of landmarks ### start ########
    # # face_landmarks_numpy = np.zeros((478, 3))
    # n = len(face_landmarks)
    # face_landmarks_numpy = np.zeros((n, 3), dtype=np.float32)

    # for i, landmark in enumerate(face_landmarks):
    #     face_landmarks_numpy[i] = [landmark.x*image_mp.width, landmark.y*image_mp.height, landmark.z]
    ### previous code for fixed number of landmarks ### end ##########

    # Convert to numpy and de-normalize x,y to pixels
    face_landmarks_numpy = np.array([(p.x, p.y, p.z) for p in face_landmarks], dtype=np.float32)
    face_landmarks_numpy[:, 0] *= image_mp.width
    face_landmarks_numpy[:, 1] *= image_mp.height

    return face_landmarks_numpy

def draw_landmarks(
        image: np.ndarray, 
        landmarks: np.ndarray, 
        color: tuple=(0, 255, 0), 
        radius: int = 3, 
        thickness: int = -1, 
        save_path: str = None
    ) -> np.ndarray:
    """ Draw face landmarks on an image, with optional saving.

    Args:
        image (np.ndarray): Original image (BGR).
        landmarks (np.ndarray): (N,3) array of landmarks (x,y,z).
        color (tuple): BGR color for landmarks (default: green).
        radius (int): Circle radius.
        thickness (int): Circle thickness (-1 fills the circle).
        save_path (str, optional): If provided, save the output image here.

    Returns:
        np.ndarray: Copy of the image with landmarks drawn.
    """
    output = image.copy()
    for (x, y, z) in landmarks:
        cv2.circle(output, (int(x), int(y)), radius, color, thickness)

    if save_path is not None:
        cv2.imwrite(save_path, output)
        print(f"Landmark image saved to {save_path}")

    return output

if __name__ == "__main__":  

    model_path = os.path.join(os.path.dirname(__file__), 'face_landmarker.task')
    
    
    # get to the previous directory
    pdir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_image_path = os.path.join(pdir, 'samples', 'kjspa_close.jpg')
    output_image_path = os.path.join(pdir, 'outputs', 'kjspa_close_lm.jpg')

    # Load MediaPipe model
    detector = load_mediapipe_model(model_path, rmode_option='image')

    # Read input image
    image = cv2.imread(input_image_path)
    if image is None:
        print(f"Failed to read image from {input_image_path}")
        sys.exit(1)

    # Run MediaPipe face landmark detection
    landmarks = run_mediapipe(image, detector)
    if landmarks is None:
        print("No landmarks detected.")
        sys.exit(1)

    # Draw and save landmarks
    output_image = draw_landmarks(image, landmarks, save_path=output_image_path)