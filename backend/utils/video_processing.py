import cv2
import os

def extract_frames(video_path, max_frames=20):
    """
    Extracts a limited number of frames from a video.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        return []

    # Calculate interval to pick frames evenly
    interval = max(1, total_frames // max_frames)
    
    count = 0
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        if count % interval == 0:
            frames.append(frame)
        count += 1
        
    cap.release()
    return frames
