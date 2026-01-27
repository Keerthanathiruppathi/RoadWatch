"""
Object Detection Module
Uses YOLO for detecting vehicles, persons, and traffic elements
"""

import cv2
import torch
import numpy as np
import logging
from typing import List, Tuple


logger = logging.getLogger(__name__)


class ObjectDetector:
    """
    Detects objects in frames using YOLOv8
    """
    
    # COCO dataset class names
    COCO_CLASSES = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
        'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
        'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
        'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
        'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
        'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
        'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
        'toothbrush'
    ]
    
    def __init__(self, model_name='yolov8n', confidence_threshold=0.5, 
                 iou_threshold=0.45, device='cpu'):
        """
        Initialize object detector
        
        Args:
            model_name: Name of YOLO model to use
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IOU threshold for NMS
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.model = None
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load YOLO model"""
        try:
            from ultralytics import YOLO
            
            logger.info(f"Loading {self.model_name} model...")
            self.model = YOLO(f"{self.model_name}.pt")
            
            # Set device
            if self.device == 'cuda' and torch.cuda.is_available():
                self.model.to('cuda')
                logger.info("Using CUDA for inference")
            else:
                self.model.to('cpu')
                logger.info("Using CPU for inference")
            
            logger.info("Model loaded successfully")
            
        except ImportError:
            logger.error("ultralytics not installed. Please install: pip install ultralytics")
            raise
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def detect(self, frame):
        """
        Detect objects in frame
        
        Args:
            frame: Input frame (numpy array)
            
        Returns:
            List of detections, each detection is (bbox, class_id, confidence, class_name)
            where bbox is [x1, y1, x2, y2]
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        # Run inference
        results = self.model(frame, conf=self.confidence_threshold, 
                           iou=self.iou_threshold, verbose=False)
        
        detections = []
        
        # Process results
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Get confidence and class
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                
                # Get class name
                class_name = self.COCO_CLASSES[class_id] if class_id < len(self.COCO_CLASSES) else f"class_{class_id}"
                
                detections.append(([x1, y1, x2, y2], class_id, confidence, class_name))
        
        return detections
    
    def filter_detections(self, detections, class_ids=None):
        """
        Filter detections by class IDs
        
        Args:
            detections: List of detections from detect()
            class_ids: List of class IDs to keep (None to keep all)
            
        Returns:
            Filtered list of detections
        """
        if class_ids is None:
            return detections
        
        filtered = [d for d in detections if d[1] in class_ids]
        return filtered
    
    def get_vehicle_detections(self, detections):
        """
        Get only vehicle detections
        
        Args:
            detections: List of detections
            
        Returns:
            List of vehicle detections
        """
        # COCO vehicle classes: car(2), motorcycle(3), bus(5), truck(7)
        vehicle_classes = [2, 3, 5, 7]
        return self.filter_detections(detections, vehicle_classes)
    
    def get_person_detections(self, detections):
        """
        Get only person detections
        
        Args:
            detections: List of detections
            
        Returns:
            List of person detections
        """
        return self.filter_detections(detections, [0])
    
    def get_traffic_light_detections(self, detections):
        """
        Get only traffic light detections
        
        Args:
            detections: List of detections
            
        Returns:
            List of traffic light detections
        """
        return self.filter_detections(detections, [9])
    
    def detect_traffic_light_status(self, frame, bbox):
        """
        Detect traffic light status (red/yellow/green)
        
        Args:
            frame: Input frame
            bbox: Bounding box of traffic light
            
        Returns:
            Traffic light status ('red', 'yellow', 'green', or None)
        """
        x1, y1, x2, y2 = map(int, bbox)
        
        # Extract traffic light region
        if x2 <= x1 or y2 <= y1:
            return None
        
        traffic_light_region = frame[y1:y2, x1:x2]
        
        if traffic_light_region.size == 0:
            return None
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(traffic_light_region, cv2.COLOR_BGR2HSV)
        
        # Define color ranges in HSV
        # Red (two ranges due to hue wrap-around)
        red_lower1 = np.array([0, 100, 100])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([160, 100, 100])
        red_upper2 = np.array([180, 255, 255])
        
        # Yellow
        yellow_lower = np.array([20, 100, 100])
        yellow_upper = np.array([30, 255, 255])
        
        # Green
        green_lower = np.array([40, 100, 100])
        green_upper = np.array([80, 255, 255])
        
        # Create masks
        red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
        red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
        red_mask = red_mask1 + red_mask2
        
        yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
        green_mask = cv2.inRange(hsv, green_lower, green_upper)
        
        # Count pixels
        red_pixels = cv2.countNonZero(red_mask)
        yellow_pixels = cv2.countNonZero(yellow_mask)
        green_pixels = cv2.countNonZero(green_mask)
        
        # Determine status based on which color has most pixels
        max_pixels = max(red_pixels, yellow_pixels, green_pixels)
        
        if max_pixels == 0:
            return None
        
        if red_pixels == max_pixels:
            return 'red'
        elif yellow_pixels == max_pixels:
            return 'yellow'
        else:
            return 'green'
