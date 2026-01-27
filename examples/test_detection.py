#!/usr/bin/env python3
"""
Test the object detection module
"""

import sys
import os
import cv2

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.detectors.object_detector import ObjectDetector
from src.utils.drawing import draw_bbox, Colors


def test_detection():
    """Test object detection on webcam"""
    print("Testing object detection...")
    print("Press 'q' to quit")
    
    # Initialize detector
    detector = ObjectDetector(model_name='yolov8n', confidence_threshold=0.5)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Detect objects
        detections = detector.detect(frame)
        
        # Draw detections
        for bbox, class_id, confidence, class_name in detections:
            label = f"{class_name} {confidence:.2f}"
            draw_bbox(frame, bbox, label, Colors.GREEN)
        
        # Show info
        info_text = f"Frame: {frame_count} | Detections: {len(detections)}"
        cv2.putText(frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, Colors.GREEN, 2)
        
        # Display
        cv2.imshow('Object Detection Test', frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"Processed {frame_count} frames")


if __name__ == '__main__':
    test_detection()
