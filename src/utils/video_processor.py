"""
Video Processing Utilities
Functions for video input/output and frame processing
"""

import cv2
import os
from datetime import datetime
import logging


logger = logging.getLogger(__name__)


class VideoProcessor:
    """
    Handles video input and output operations
    """
    
    def __init__(self, source=0, output_dir="output", save_output=False):
        """
        Initialize video processor
        
        Args:
            source: Video source (0 for webcam, or path to video file)
            output_dir: Directory to save output videos
            save_output: Whether to save processed video
        """
        self.source = source
        self.output_dir = output_dir
        self.save_output = save_output
        self.cap = None
        self.writer = None
        
        # Create output directory
        if save_output and not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def open(self):
        """Open video source"""
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")
        
        logger.info(f"Video source opened: {self.source}")
        
        # Get video properties
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video properties: {self.width}x{self.height} @ {self.fps} FPS")
        
        # Initialize video writer if needed
        if self.save_output:
            self._init_writer()
    
    def _init_writer(self):
        """Initialize video writer for output"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(self.output_dir, f"roadwatch_{timestamp}.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(output_path, fourcc, self.fps, 
                                     (self.width, self.height))
        
        if not self.writer.isOpened():
            logger.warning(f"Failed to initialize video writer: {output_path}")
            self.writer = None
        else:
            logger.info(f"Output video: {output_path}")
    
    def read_frame(self):
        """
        Read next frame from video
        
        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None:
            raise RuntimeError("Video source not opened. Call open() first.")
        
        ret, frame = self.cap.read()
        return ret, frame
    
    def write_frame(self, frame):
        """
        Write frame to output video
        
        Args:
            frame: Frame to write
        """
        if self.writer is not None:
            self.writer.write(frame)
    
    def release(self):
        """Release video resources"""
        if self.cap is not None:
            self.cap.release()
            logger.info("Video capture released")
        
        if self.writer is not None:
            self.writer.release()
            logger.info("Video writer released")
        
        cv2.destroyAllWindows()
    
    def get_fps(self):
        """Get video frame rate"""
        return self.fps
    
    def get_frame_dimensions(self):
        """Get frame dimensions (width, height)"""
        return self.width, self.height
    
    def __enter__(self):
        """Context manager entry"""
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.release()


def save_violation_snapshot(frame, violation_type, object_id, output_dir="output/violations"):
    """
    Save snapshot of violation
    
    Args:
        frame: Frame containing violation
        violation_type: Type of violation
        object_id: ID of violating object
        output_dir: Directory to save snapshots
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{violation_type}_id{object_id}_{timestamp}.jpg"
    filepath = os.path.join(output_dir, filename)
    
    cv2.imwrite(filepath, frame)
    logger.info(f"Violation snapshot saved: {filepath}")
    
    return filepath


def resize_frame(frame, width=None, height=None, keep_aspect_ratio=True):
    """
    Resize frame to specified dimensions
    
    Args:
        frame: Input frame
        width: Target width (None to auto-calculate)
        height: Target height (None to auto-calculate)
        keep_aspect_ratio: Whether to maintain aspect ratio
        
    Returns:
        Resized frame
    """
    h, w = frame.shape[:2]
    
    if width is None and height is None:
        return frame
    
    if keep_aspect_ratio:
        if width is not None:
            ratio = width / w
            height = int(h * ratio)
        elif height is not None:
            ratio = height / h
            width = int(w * ratio)
    
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return resized


def adjust_brightness(frame, alpha=1.0, beta=0):
    """
    Adjust frame brightness and contrast
    
    Args:
        frame: Input frame
        alpha: Contrast control (1.0 = no change)
        beta: Brightness control (0 = no change)
        
    Returns:
        Adjusted frame
    """
    adjusted = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
    return adjusted


class FrameBuffer:
    """
    Buffer for storing recent frames
    """
    
    def __init__(self, max_size=30):
        """
        Initialize frame buffer
        
        Args:
            max_size: Maximum number of frames to store
        """
        self.max_size = max_size
        self.frames = []
        self.frame_numbers = []
    
    def add(self, frame, frame_number):
        """
        Add frame to buffer
        
        Args:
            frame: Frame to add
            frame_number: Frame number/timestamp
        """
        self.frames.append(frame.copy())
        self.frame_numbers.append(frame_number)
        
        # Remove oldest frames if buffer is full
        while len(self.frames) > self.max_size:
            self.frames.pop(0)
            self.frame_numbers.pop(0)
    
    def get_recent(self, n=1):
        """
        Get n most recent frames
        
        Args:
            n: Number of frames to retrieve
            
        Returns:
            List of frames
        """
        if n > len(self.frames):
            n = len(self.frames)
        return self.frames[-n:]
    
    def clear(self):
        """Clear buffer"""
        self.frames = []
        self.frame_numbers = []
