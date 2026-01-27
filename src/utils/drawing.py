"""
Drawing Utilities
Functions for drawing bounding boxes, labels, and violation overlays
"""

import cv2
import numpy as np


class Colors:
    """Color palette for visualizations"""
    RED = (0, 0, 255)
    GREEN = (0, 255, 0)
    BLUE = (255, 0, 0)
    YELLOW = (0, 255, 255)
    ORANGE = (0, 165, 255)
    PURPLE = (255, 0, 255)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    CYAN = (255, 255, 0)


def draw_bbox(frame, bbox, label, color=(0, 255, 0), thickness=2):
    """
    Draw bounding box with label on frame
    
    Args:
        frame: Input frame (numpy array)
        bbox: Bounding box [x1, y1, x2, y2]
        label: Text label to display
        color: Box color (BGR tuple)
        thickness: Line thickness
    """
    x1, y1, x2, y2 = map(int, bbox)
    
    # Draw rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Draw label background
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    label_w, label_h = label_size
    
    cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
    
    # Draw label text
    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, Colors.WHITE, 1, cv2.LINE_AA)


def draw_violation(frame, bbox, violation_type, object_id=None):
    """
    Draw violation highlight on frame
    
    Args:
        frame: Input frame
        bbox: Bounding box of violating object
        violation_type: Type of violation
        object_id: Optional object ID
    """
    x1, y1, x2, y2 = map(int, bbox)
    
    # Draw thick red rectangle for violation
    cv2.rectangle(frame, (x1, y1), (x2, y2), Colors.RED, 3)
    
    # Create violation label
    label = f"VIOLATION: {violation_type}"
    if object_id is not None:
        label += f" (ID: {object_id})"
    
    # Draw violation label with red background
    font_scale = 0.7
    font_thickness = 2
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 
                                     font_scale, font_thickness)
    label_w, label_h = label_size
    
    # Position above bbox
    label_y = max(y1 - 10, label_h + 10)
    cv2.rectangle(frame, (x1, label_y - label_h - 10), 
                  (x1 + label_w + 10, label_y), Colors.RED, -1)
    
    cv2.putText(frame, label, (x1 + 5, label_y - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, Colors.WHITE, 
                font_thickness, cv2.LINE_AA)


def draw_tracking_info(frame, tracked_objects, show_trajectory=True):
    """
    Draw tracking information for all tracked objects
    
    Args:
        frame: Input frame
        tracked_objects: Dictionary from tracker.get_tracked_objects()
        show_trajectory: Whether to show object trajectories
    """
    for object_id, (centroid, bbox, class_id, info) in tracked_objects.items():
        # Draw centroid
        cv2.circle(frame, tuple(centroid), 4, Colors.CYAN, -1)
        
        # Draw object ID
        cv2.putText(frame, f"ID: {object_id}", 
                   (centroid[0] - 10, centroid[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, Colors.CYAN, 1, cv2.LINE_AA)
        
        # Draw trajectory
        if show_trajectory and 'positions' in info:
            positions = info['positions']
            if len(positions) > 1:
                for i in range(1, len(positions)):
                    cv2.line(frame, tuple(positions[i-1]), tuple(positions[i]), 
                            Colors.YELLOW, 2)


def draw_detection_zones(frame, zones, color=Colors.GREEN, thickness=2):
    """
    Draw detection zones on frame
    
    Args:
        frame: Input frame
        zones: List of zones, each zone is [x1, y1, x2, y2]
        color: Zone border color
        thickness: Line thickness
    """
    for zone in zones:
        x1, y1, x2, y2 = map(int, zone)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(frame, "NO PARKING ZONE", (x1 + 5, y1 + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_detection_line(frame, y_position, color=Colors.BLUE, thickness=2):
    """
    Draw horizontal detection line
    
    Args:
        frame: Input frame
        y_position: Y coordinate of line (0-1 for relative, >1 for absolute)
        color: Line color
        thickness: Line thickness
    """
    height = frame.shape[0]
    
    # Convert relative to absolute position
    if y_position <= 1.0:
        y_abs = int(y_position * height)
    else:
        y_abs = int(y_position)
    
    width = frame.shape[1]
    cv2.line(frame, (0, y_abs), (width, y_abs), color, thickness)
    cv2.putText(frame, "DETECTION LINE", (10, y_abs - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_stats(frame, stats):
    """
    Draw statistics overlay on frame
    
    Args:
        frame: Input frame
        stats: Dictionary of statistics to display
    """
    # Create semi-transparent overlay
    overlay = frame.copy()
    height, width = frame.shape[:2]
    
    # Draw background rectangle
    cv2.rectangle(overlay, (10, 10), (300, 150), Colors.BLACK, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Draw stats text
    y_offset = 35
    cv2.putText(frame, "=== RoadWatch Stats ===", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, Colors.GREEN, 2, cv2.LINE_AA)
    
    y_offset += 25
    for key, value in stats.items():
        text = f"{key}: {value}"
        cv2.putText(frame, text, (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, Colors.WHITE, 1, cv2.LINE_AA)
        y_offset += 20


def draw_helmet_detection(frame, bbox, has_helmet, confidence):
    """
    Draw helmet detection result
    
    Args:
        frame: Input frame
        bbox: Bounding box of person/rider
        has_helmet: Boolean indicating helmet presence
        confidence: Detection confidence
    """
    x1, y1, x2, y2 = map(int, bbox)
    
    color = Colors.GREEN if has_helmet else Colors.RED
    status = "HELMET" if has_helmet else "NO HELMET"
    
    # Draw indicator circle at top of bbox
    center_x = (x1 + x2) // 2
    cv2.circle(frame, (center_x, y1 - 10), 8, color, -1)
    
    # Draw status text
    label = f"{status} ({confidence:.2f})"
    cv2.putText(frame, label, (x1, y1 - 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)


def create_output_frame(frame, title="RoadWatch Detection"):
    """
    Add title bar to output frame
    
    Args:
        frame: Input frame
        title: Title text
        
    Returns:
        Frame with title bar
    """
    height, width = frame.shape[:2]
    
    # Create title bar
    title_bar = np.zeros((50, width, 3), dtype=np.uint8)
    cv2.putText(title_bar, title, (10, 35),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, Colors.GREEN, 2, cv2.LINE_AA)
    
    # Add timestamp
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(title_bar, timestamp, (width - 250, 35),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, Colors.WHITE, 1, cv2.LINE_AA)
    
    # Concatenate title bar with frame
    output = np.vstack([title_bar, frame])
    
    return output
