"""
Violation Detector Module
Main module for detecting various traffic violations
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Tuple, Any


logger = logging.getLogger(__name__)


class ViolationDetector:
    """
    Detects various types of traffic violations
    """
    
    def __init__(self, config):
        """
        Initialize violation detector
        
        Args:
            config: Configuration dictionary with violation parameters
        """
        self.config = config
        self.violations_config = config.get('violations', {})
        
        # Calibration parameters (should be set per camera installation)
        # Get from config or use default (frame height represents 30 meters)
        # This MUST be calibrated for accurate speed detection
        self.pixels_per_meter_calibration = self.violations_config.get(
            'speeding', {}
        ).get('frame_height_meters', 30.0)
        
        # Store detected violations
        self.detected_violations = []
        self.violation_counts = {
            'speeding': 0,
            'wrong_way': 0,
            'no_helmet': 0,
            'red_light': 0,
            'no_parking': 0,
            'lane_violation': 0
        }
        
        # Track objects that have already been flagged
        self.flagged_objects = set()
    
    def detect_speeding(self, object_id, velocity, tracker, frame_height):
        """
        Detect speeding violation
        
        Args:
            object_id: ID of the object
            velocity: Velocity in pixels per second
            tracker: Object tracker instance
            frame_height: Frame height for calibration
            
        Returns:
            Tuple of (is_violation, speed_kmh)
            
        Note:
            Speed calculation requires proper calibration of pixels_per_meter.
            Default calibration assumes frame height represents 30 meters.
            This MUST be adjusted per camera installation for accuracy.
        """
        if not self.violations_config.get('speeding', {}).get('enabled', False):
            return False, 0
        
        if velocity is None:
            return False, 0
        
        # Calibration: calculate pixels per meter
        # This should be set during camera installation by measuring known distances
        pixels_per_meter = frame_height / self.pixels_per_meter_calibration
        velocity_mps = velocity / pixels_per_meter
        velocity_kmh = velocity_mps * 3.6
        
        speed_limit = self.violations_config.get('speeding', {}).get('speed_limit_kmh', 60)
        
        is_violation = velocity_kmh > speed_limit
        
        if is_violation and object_id not in self.flagged_objects:
            logger.info(f"Speeding violation detected: Object {object_id} at {velocity_kmh:.1f} km/h")
            self.violation_counts['speeding'] += 1
            self.flagged_objects.add(object_id)
        
        return is_violation, velocity_kmh
    
    def detect_wrong_way(self, object_id, direction, tracker):
        """
        Detect wrong-way driving
        
        Args:
            object_id: ID of the object
            direction: Current direction of movement
            tracker: Object tracker instance
            
        Returns:
            Boolean indicating violation
        """
        if not self.violations_config.get('wrong_way', {}).get('enabled', False):
            return False
        
        if direction is None:
            return False
        
        expected_direction = self.violations_config.get('wrong_way', {}).get('expected_direction', 'down')
        
        # Define opposite directions
        opposite = {
            'up': 'down',
            'down': 'up',
            'left': 'right',
            'right': 'left'
        }
        
        is_violation = direction == opposite.get(expected_direction)
        
        if is_violation and object_id not in self.flagged_objects:
            logger.info(f"Wrong-way violation detected: Object {object_id} going {direction}")
            self.violation_counts['wrong_way'] += 1
            self.flagged_objects.add(object_id)
        
        return is_violation
    
    def detect_no_helmet(self, bbox, frame, class_id):
        """
        Detect no helmet violation for motorcycle riders
        
        Args:
            bbox: Bounding box of the person/rider
            frame: Current frame
            class_id: Class ID (should be motorcycle or person)
            
        Returns:
            Tuple of (is_violation, confidence)
            
        Note:
            This is a simplified placeholder implementation using color-based heuristics.
            In production, this should be replaced with a specialized helmet detection ML model.
            Current implementation assumes darker colors in head region indicate helmet presence.
        """
        if not self.violations_config.get('no_helmet', {}).get('enabled', False):
            return False, 0.0
        
        # This is a simplified version. In production, you would use a
        # specialized helmet detection model
        
        # For motorcycles (class_id 3), check for person detection nearby
        # This is a placeholder - real implementation would need helmet classification
        
        # Assume basic heuristic: check upper portion of bbox for helmet-like object
        x1, y1, x2, y2 = map(int, bbox)
        
        # Extract head region (top 1/4 of bbox)
        head_height = (y2 - y1) // 4
        head_region = frame[y1:y1+head_height, x1:x2]
        
        # Simple color-based heuristic (helmets are often dark or bright colored)
        # This is very simplified and should be replaced with proper ML model
        if head_region.size == 0:
            return False, 0.0
        
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
        
        # Check for dark colors (typical helmet colors)
        # Helmet detection threshold: darker regions (V < 150) might indicate helmet
        # This value may need adjustment based on lighting conditions
        # In practice, a trained ML model should replace this heuristic
        helmet_detection_threshold = 150
        mean_value = np.mean(hsv[:, :, 2])
        
        # Very simplified logic - should be replaced with actual ML model
        has_helmet = mean_value < helmet_detection_threshold
        confidence = 0.6  # Placeholder confidence
        
        is_violation = not has_helmet
        
        return is_violation, confidence
    
    def detect_red_light_violation(self, object_id, bbox, traffic_light_status, frame_height):
        """
        Detect red light violation
        
        Args:
            object_id: ID of the vehicle
            bbox: Bounding box of the vehicle
            traffic_light_status: Status of traffic light ('red', 'yellow', 'green', or None)
            frame_height: Frame height
            
        Returns:
            Boolean indicating violation
        """
        if not self.violations_config.get('red_light', {}).get('enabled', False):
            return False
        
        if traffic_light_status != 'red':
            return False
        
        # Check if vehicle crossed stop line during red light
        stop_line_y = self.violations_config.get('red_light', {}).get('stop_line_y', 0.7)
        stop_line_abs = int(stop_line_y * frame_height)
        
        x1, y1, x2, y2 = bbox
        vehicle_bottom = y2
        
        is_violation = vehicle_bottom > stop_line_abs
        
        if is_violation and object_id not in self.flagged_objects:
            logger.info(f"Red light violation detected: Object {object_id}")
            self.violation_counts['red_light'] += 1
            self.flagged_objects.add(object_id)
        
        return is_violation
    
    def detect_no_parking_violation(self, object_id, bbox, tracker, stationary_threshold=50):
        """
        Detect parking in no-parking zone
        
        Args:
            object_id: ID of the vehicle
            bbox: Bounding box of the vehicle
            tracker: Object tracker instance
            stationary_threshold: Frames to consider vehicle stationary
            
        Returns:
            Boolean indicating violation
        """
        if not self.violations_config.get('no_parking', {}).get('enabled', False):
            return False
        
        zones = self.violations_config.get('no_parking', {}).get('zones', [])
        
        if len(zones) == 0:
            return False
        
        # Check if vehicle is in any no-parking zone
        x1, y1, x2, y2 = bbox
        vehicle_center_x = (x1 + x2) / 2
        vehicle_center_y = (y1 + y2) / 2
        
        in_zone = False
        for zone in zones:
            zx1, zy1, zx2, zy2 = zone
            if zx1 <= vehicle_center_x <= zx2 and zy1 <= vehicle_center_y <= zy2:
                in_zone = True
                break
        
        if not in_zone:
            return False
        
        # Check if vehicle is stationary (velocity near zero)
        velocity = tracker.get_velocity(object_id)
        is_stationary = velocity is not None and velocity < 5  # Very slow/stopped
        
        is_violation = in_zone and is_stationary
        
        if is_violation and object_id not in self.flagged_objects:
            logger.info(f"No parking violation detected: Object {object_id}")
            self.violation_counts['no_parking'] += 1
            self.flagged_objects.add(object_id)
        
        return is_violation
    
    def detect_lane_violation(self, object_id, bbox, lane_boundaries):
        """
        Detect lane violation (e.g., driving on wrong side)
        
        Args:
            object_id: ID of the vehicle
            bbox: Bounding box of the vehicle
            lane_boundaries: List of lane boundary lines
            
        Returns:
            Boolean indicating violation
        """
        if not self.violations_config.get('lane_violation', {}).get('enabled', False):
            return False
        
        # Simplified implementation - would need proper lane detection
        # This is a placeholder
        return False
    
    def get_statistics(self):
        """
        Get violation statistics
        
        Returns:
            Dictionary of violation counts
        """
        return self.violation_counts.copy()
    
    def reset_flagged_object(self, object_id):
        """
        Remove object from flagged set (when it leaves frame)
        
        Args:
            object_id: ID of the object
        """
        self.flagged_objects.discard(object_id)
    
    def get_total_violations(self):
        """
        Get total number of violations detected
        
        Returns:
            Total violation count
        """
        return sum(self.violation_counts.values())
