"""
Object Tracker Module
Implements centroid-based tracking for vehicles and persons
"""

import numpy as np
from collections import OrderedDict
from scipy.spatial import distance as dist


class ObjectTracker:
    """
    Tracks objects across frames using centroid tracking algorithm
    """
    
    def __init__(self, max_disappeared=50, max_distance=50):
        """
        Initialize the tracker
        
        Args:
            max_disappeared: Maximum frames an object can be missing before deregistered
            max_distance: Maximum distance between centroids to be considered same object
        """
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        
        # Additional tracking info
        self.object_info = OrderedDict()
        
    def register(self, centroid, bbox, class_id):
        """
        Register a new object with unique ID
        
        Args:
            centroid: (x, y) coordinates of object center
            bbox: Bounding box [x1, y1, x2, y2]
            class_id: Class ID of the detected object
        """
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.object_info[self.next_object_id] = {
            'bbox': bbox,
            'class_id': class_id,
            'positions': [centroid],
            'first_seen': True
        }
        self.next_object_id += 1
        
    def deregister(self, object_id):
        """Remove object from tracking"""
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.object_info[object_id]
        
    def update(self, detections):
        """
        Update tracked objects with new detections
        
        Args:
            detections: List of (bbox, class_id, confidence) tuples
                       where bbox is [x1, y1, x2, y2]
        
        Returns:
            Dictionary mapping object_id to (centroid, bbox, class_id, info)
        """
        # If no detections, mark all objects as disappeared
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.get_tracked_objects()
        
        # Calculate centroids for new detections
        input_centroids = np.zeros((len(detections), 2), dtype="int")
        input_bboxes = []
        input_classes = []
        
        for i, (bbox, class_id, conf) in enumerate(detections):
            x1, y1, x2, y2 = bbox
            cx = int((x1 + x2) / 2.0)
            cy = int((y1 + y2) / 2.0)
            input_centroids[i] = (cx, cy)
            input_bboxes.append(bbox)
            input_classes.append(class_id)
        
        # If no objects are being tracked, register all
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i], input_bboxes[i], input_classes[i])
        else:
            # Match existing objects to new detections
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())
            
            # Compute distance between each pair
            D = dist.cdist(np.array(object_centroids), input_centroids)
            
            # Find minimum distance for each object
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            
            used_rows = set()
            used_cols = set()
            
            # Match objects to detections
            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                    
                if D[row, col] > self.max_distance:
                    continue
                
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                
                # Update object info
                self.object_info[object_id]['bbox'] = input_bboxes[col]
                self.object_info[object_id]['class_id'] = input_classes[col]
                self.object_info[object_id]['positions'].append(input_centroids[col])
                self.object_info[object_id]['first_seen'] = False
                
                # Keep only last 30 positions for trajectory
                if len(self.object_info[object_id]['positions']) > 30:
                    self.object_info[object_id]['positions'].pop(0)
                
                used_rows.add(row)
                used_cols.add(col)
            
            # Mark unused objects as disappeared
            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)
            
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            # Register new objects
            for col in unused_cols:
                self.register(input_centroids[col], input_bboxes[col], input_classes[col])
        
        return self.get_tracked_objects()
    
    def get_tracked_objects(self):
        """
        Get all currently tracked objects
        
        Returns:
            Dictionary mapping object_id to (centroid, bbox, class_id, info)
        """
        result = {}
        for object_id in self.objects.keys():
            result[object_id] = (
                self.objects[object_id],
                self.object_info[object_id]['bbox'],
                self.object_info[object_id]['class_id'],
                self.object_info[object_id]
            )
        return result
    
    def get_velocity(self, object_id, frame_rate=30):
        """
        Calculate approximate velocity of an object
        
        Args:
            object_id: ID of the object
            frame_rate: Video frame rate
            
        Returns:
            Velocity in pixels per second (or None if insufficient data)
        """
        if object_id not in self.object_info:
            return None
        
        positions = self.object_info[object_id]['positions']
        if len(positions) < 5:
            return None
        
        # Calculate displacement over last few frames
        start_pos = np.array(positions[-5])
        end_pos = np.array(positions[-1])
        
        distance_pixels = np.linalg.norm(end_pos - start_pos)
        time_seconds = 4 / frame_rate  # 4 frames
        
        velocity = distance_pixels / time_seconds if time_seconds > 0 else 0
        return velocity
    
    def get_direction(self, object_id):
        """
        Get movement direction of an object
        
        Args:
            object_id: ID of the object
            
        Returns:
            Direction as string: 'up', 'down', 'left', 'right', or None
        """
        if object_id not in self.object_info:
            return None
        
        positions = self.object_info[object_id]['positions']
        if len(positions) < 5:
            return None
        
        # Calculate average direction over last positions
        start_pos = np.array(positions[-5])
        end_pos = np.array(positions[-1])
        
        dx = end_pos[0] - start_pos[0]
        dy = end_pos[1] - start_pos[1]
        
        # Determine primary direction
        if abs(dx) > abs(dy):
            return 'right' if dx > 0 else 'left'
        else:
            return 'down' if dy > 0 else 'up'
