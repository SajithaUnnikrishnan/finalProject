"""
Video Processing Module for Emotion Recognition.
Handles video frame extraction and face detection.
"""

import cv2
import numpy as np
import os


class VideoProcessor:
    """Processes video files for facial emotion recognition."""
    
    def __init__(self, haar_cascade_path, target_height=112, target_width=112):
        """
        Initialize the video processor.
        
        Args:
            haar_cascade_path: Path to Haar cascade XML file for face detection
            target_height: Target height for processed frames
            target_width: Target width for processed frames
        """
        self.target_height = target_height
        self.target_width = target_width
        self.face_cascade = cv2.CascadeClassifier(haar_cascade_path)
        
        if self.face_cascade.empty():
            raise ValueError(f"Failed to load Haar cascade from: {haar_cascade_path}")
    
    def extract_frames(self, video_path, num_frames=32):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        if total_frames <= num_frames:
            frame_indices = list(range(total_frames))
        else:
            step = total_frames / num_frames
            frame_indices = [int(i * step) for i in range(num_frames)]
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if ret:
                processed_frame = self._process_frame(frame)
                if processed_frame is not None:
                    frames.append(processed_frame)
        
        cap.release()
        
        if len(frames) == 0:
            raise ValueError("No valid frames extracted from video")
        
        return np.array(frames)
    
    def _process_frame(self, frame):
        """
        Process a single frame: detect face, crop, and resize.
        Returns:
            Processed RGB frame or None if no face detected
        """
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Determine face region
        x, y, w, h = 0, 0, 0, 0
        if len(faces) == 0:
            # If no face detected, use center crop
            H, W = frame.shape[:2]
            size = min(H, W)
            y = (H - size) // 2
            x = (W - size) // 2
            w = h = size
        else:
            # Use the largest detected face
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            
            # Add padding around face
            padding = int(0.2 * max(fw, fh))
            x = max(0, fx - padding)
            y = max(0, fy - padding)
            w = min(frame.shape[1] - x, fw + 2 * padding)
            h = min(frame.shape[0] - y, fh + 2 * padding)

        # Crop from ORIGINAL frame (RGB) - OpenCV loads as BGR, convert to RGB
        face_region = frame[y:y+h, x:x+w]
        face_rgb = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)
        
        # Resize to target dimensions
        face_resized = cv2.resize(face_rgb, (self.target_width, self.target_height))
        
        # Normalize pixel values
        face_normalized = face_resized.astype(np.float32) / 255.0
        
        return face_normalized
    
    def process_video(self, video_path, num_frames=32):
        """
        Complete video processing pipeline.
        Returns:
            numpy array ready for model input (batch, height, width, 3)
        """
        frames = self.extract_frames(video_path, num_frames)
        # frames is already (Batch, H, W, 3) because _process_frame returns 3-channel
        return frames
