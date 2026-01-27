"""
RoadWatch Main System
Integrates detection, tracking, and violation detection
"""

import cv2
import yaml
import logging
import os
from datetime import datetime

from src.detectors.object_detector import ObjectDetector
from src.detectors.violation_detector import ViolationDetector
from src.utils.tracker import ObjectTracker
from src.utils.video_processor import VideoProcessor, save_violation_snapshot
from src.utils.drawing import (
    draw_bbox, draw_violation, draw_tracking_info, draw_stats,
    draw_detection_zones, draw_detection_line, create_output_frame, Colors
)


class RoadWatch:
    """
    Main RoadWatch system for traffic violation detection
    """
    
    def __init__(self, config_path='config.yaml'):
        """
        Initialize RoadWatch system
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Setup logging
        self._setup_logging()
        
        # Initialize components
        self.logger = logging.getLogger(__name__)
        self.logger.info("Initializing RoadWatch system...")
        
        # Initialize object detector
        model_config = self.config.get('model', {})
        self.detector = ObjectDetector(
            model_name=model_config.get('name', 'yolov8n'),
            confidence_threshold=model_config.get('confidence_threshold', 0.5),
            iou_threshold=model_config.get('iou_threshold', 0.45),
            device=model_config.get('device', 'cpu')
        )
        
        # Initialize tracker
        tracking_config = self.config.get('tracking', {})
        self.tracker = ObjectTracker(
            max_disappeared=tracking_config.get('max_disappeared', 30),
            max_distance=tracking_config.get('max_distance', 50)
        )
        
        # Initialize violation detector
        self.violation_detector = ViolationDetector(self.config)
        
        # Initialize video processor
        video_config = self.config.get('video', {})
        self.video_processor = VideoProcessor(
            source=video_config.get('input_source', 0),
            output_dir=video_config.get('output_dir', 'output'),
            save_output=video_config.get('save_violations', True)
        )
        
        # Statistics
        self.frame_count = 0
        self.total_detections = 0
        self.total_violations = 0
        
        self.logger.info("RoadWatch system initialized successfully")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def _setup_logging(self):
        """Setup logging configuration"""
        log_config = self.config.get('logging', {})
        log_level = log_config.get('level', 'INFO')
        
        # Create logs directory
        if log_config.get('save_logs', True):
            log_file = log_config.get('log_file', 'logs/roadwatch.log')
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            
            logging.basicConfig(
                level=getattr(logging, log_level),
                format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                handlers=[
                    logging.FileHandler(log_file),
                    logging.StreamHandler()
                ]
            )
        else:
            logging.basicConfig(
                level=getattr(logging, log_level),
                format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
    
    def process_frame(self, frame):
        """
        Process a single frame
        
        Args:
            frame: Input frame
            
        Returns:
            Processed frame with annotations
        """
        self.frame_count += 1
        frame_height, frame_width = frame.shape[:2]
        
        # Detect objects
        detections = self.detector.detect(frame)
        self.total_detections += len(detections)
        
        # Filter for vehicles and persons
        vehicle_detections = self.detector.get_vehicle_detections(detections)
        
        # Prepare detections for tracker (bbox, class_id, confidence)
        tracker_input = [(d[0], d[1], d[2]) for d in vehicle_detections]
        
        # Update tracker
        tracked_objects = self.tracker.update(tracker_input)
        
        # Check for violations
        violations_in_frame = []
        
        for object_id, (centroid, bbox, class_id, info) in tracked_objects.items():
            # Get velocity and direction
            velocity = self.tracker.get_velocity(object_id)
            direction = self.tracker.get_direction(object_id)
            
            # Check for speeding
            is_speeding, speed_kmh = self.violation_detector.detect_speeding(
                object_id, velocity, self.tracker, frame_height
            )
            
            if is_speeding:
                violations_in_frame.append((object_id, bbox, 'SPEEDING', f'{speed_kmh:.1f} km/h'))
                self.total_violations += 1
            
            # Check for wrong-way driving
            is_wrong_way = self.violation_detector.detect_wrong_way(
                object_id, direction, self.tracker
            )
            
            if is_wrong_way:
                violations_in_frame.append((object_id, bbox, 'WRONG WAY', direction))
                self.total_violations += 1
            
            # Check for no-helmet (for motorcycles)
            if class_id == 3:  # Motorcycle
                is_no_helmet, confidence = self.violation_detector.detect_no_helmet(
                    bbox, frame, class_id
                )
                
                if is_no_helmet:
                    violations_in_frame.append((object_id, bbox, 'NO HELMET', f'{confidence:.2f}'))
                    self.total_violations += 1
            
            # Check for no-parking violation
            is_no_parking = self.violation_detector.detect_no_parking_violation(
                object_id, bbox, self.tracker
            )
            
            if is_no_parking:
                violations_in_frame.append((object_id, bbox, 'NO PARKING', ''))
                self.total_violations += 1
        
        # Draw annotations
        output_frame = frame.copy()
        
        # Draw detection zones if configured
        no_parking_zones = self.config.get('violations', {}).get('no_parking', {}).get('zones', [])
        if len(no_parking_zones) > 0:
            draw_detection_zones(output_frame, no_parking_zones, Colors.ORANGE)
        
        # Draw detection line for speed/red light detection
        if self.config.get('violations', {}).get('speeding', {}).get('enabled', False):
            detection_line_y = self.config.get('violations', {}).get('speeding', {}).get('detection_line_y', 0.5)
            draw_detection_line(output_frame, detection_line_y, Colors.BLUE)
        
        # Draw tracked objects
        draw_tracking_info(output_frame, tracked_objects, show_trajectory=True)
        
        # Draw bounding boxes for all detections
        for bbox, class_id, confidence, class_name in detections:
            color = Colors.GREEN
            label = f"{class_name} {confidence:.2f}"
            draw_bbox(output_frame, bbox, label, color)
        
        # Draw violations
        for object_id, bbox, violation_type, extra_info in violations_in_frame:
            draw_violation(output_frame, bbox, f"{violation_type} {extra_info}", object_id)
            
            # Save violation snapshot
            if self.config.get('video', {}).get('save_violations', True):
                save_violation_snapshot(frame, violation_type, object_id)
        
        # Draw statistics
        stats = {
            'Frame': self.frame_count,
            'Objects': len(tracked_objects),
            'Detections': len(detections),
            'Violations': self.violation_detector.get_total_violations()
        }
        draw_stats(output_frame, stats)
        
        # Add title bar
        output_frame = create_output_frame(output_frame, "RoadWatch - Traffic Violation Detection")
        
        return output_frame
    
    def run(self):
        """
        Run RoadWatch system on video stream
        """
        self.logger.info("Starting RoadWatch system...")
        
        try:
            # Open video source
            self.video_processor.open()
            
            video_config = self.config.get('video', {})
            display_realtime = video_config.get('display_realtime', True)
            
            # Process frames
            while True:
                ret, frame = self.video_processor.read_frame()
                
                if not ret:
                    self.logger.info("End of video stream")
                    break
                
                # Process frame
                output_frame = self.process_frame(frame)
                
                # Save frame
                if self.video_processor.save_output:
                    self.video_processor.write_frame(output_frame)
                
                # Display frame
                if display_realtime:
                    cv2.imshow('RoadWatch', output_frame)
                    
                    # Check for quit
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        self.logger.info("User requested quit")
                        break
                
                # Log progress every 100 frames
                if self.frame_count % 100 == 0:
                    self.logger.info(f"Processed {self.frame_count} frames, "
                                   f"Detected {self.total_violations} violations")
        
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        
        except Exception as e:
            self.logger.error(f"Error during processing: {e}", exc_info=True)
        
        finally:
            # Cleanup
            self.video_processor.release()
            
            # Print final statistics
            self.logger.info("=" * 50)
            self.logger.info("RoadWatch Session Summary")
            self.logger.info("=" * 50)
            self.logger.info(f"Total frames processed: {self.frame_count}")
            self.logger.info(f"Total detections: {self.total_detections}")
            self.logger.info(f"Total violations: {self.total_violations}")
            self.logger.info(f"Violation breakdown:")
            for violation_type, count in self.violation_detector.get_statistics().items():
                self.logger.info(f"  {violation_type}: {count}")
            self.logger.info("=" * 50)


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='RoadWatch Traffic Violation Detection System')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--source', type=str, default=None,
                       help='Video source (overrides config)')
    
    args = parser.parse_args()
    
    # Create RoadWatch system
    roadwatch = RoadWatch(config_path=args.config)
    
    # Override video source if provided
    if args.source is not None:
        roadwatch.video_processor.source = args.source
    
    # Run system
    roadwatch.run()


if __name__ == '__main__':
    main()
