# RoadWatch Architecture & Implementation Guide

## System Architecture

RoadWatch is a modular computer vision system built on the following components:

### 1. Core Components

#### Object Detection (`src/detectors/object_detector.py`)
- **Purpose**: Detect vehicles, persons, and traffic elements in video frames
- **Technology**: YOLOv8 (You Only Look Once v8)
- **Classes Detected**:
  - Vehicles: car, motorcycle, bus, truck
  - Persons: pedestrians, riders
  - Traffic elements: traffic lights
- **Features**:
  - Real-time object detection
  - Configurable confidence and IOU thresholds
  - Traffic light status detection (red/yellow/green)
  - GPU and CPU support

#### Object Tracking (`src/utils/tracker.py`)
- **Purpose**: Track objects across multiple frames
- **Algorithm**: Centroid-based tracking
- **Features**:
  - Assigns unique IDs to detected objects
  - Maintains object trajectories
  - Calculates velocity and direction
  - Handles object disappearance and reappearance
- **Tracking Logic**:
  1. Computes centroids of detected objects
  2. Matches new detections to existing tracks using distance metrics
  3. Registers new objects or deregisters disappeared objects
  4. Maintains position history for trajectory analysis

#### Violation Detection (`src/detectors/violation_detector.py`)
- **Purpose**: Identify traffic violations based on tracked object behavior
- **Violation Types**:

  1. **Speeding Detection**
     - Calculates velocity from frame-to-frame displacement
     - Converts pixel velocity to km/h using calibration
     - Compares against configured speed limit
     - Flags vehicles exceeding limit

  2. **Wrong-Way Detection**
     - Analyzes movement direction from trajectory
     - Compares against expected traffic flow direction
     - Flags vehicles moving opposite to expected direction

  3. **No Helmet Detection**
     - Analyzes head region of motorcycle riders
     - Uses color-based heuristics (placeholder for ML model)
     - Production system should use specialized helmet classification model

  4. **Red Light Violation**
     - Monitors traffic light status
     - Checks vehicle position relative to stop line
     - Flags vehicles crossing stop line during red light

  5. **No Parking Violation**
     - Monitors defined no-parking zones
     - Detects stationary vehicles in these zones
     - Flags vehicles parked in restricted areas

  6. **Lane Violation**
     - Placeholder for lane detection logic
     - Can be extended with lane boundary detection

#### Video Processing (`src/utils/video_processor.py`)
- **Purpose**: Handle video input/output operations
- **Features**:
  - Support for webcam, video files, and RTSP streams
  - Frame reading and buffering
  - Video writing for processed output
  - Context manager support for resource management

#### Visualization (`src/utils/drawing.py`)
- **Purpose**: Annotate frames with detection results
- **Features**:
  - Bounding box drawing with labels
  - Violation highlighting
  - Trajectory visualization
  - Detection zones and lines
  - Real-time statistics overlay
  - Title bar with timestamp

### 2. Main System Integration (`src/roadwatch.py`)

The RoadWatch class integrates all components:

```python
RoadWatch
├── ObjectDetector (YOLOv8)
├── ObjectTracker (Centroid tracking)
├── ViolationDetector (Rule-based)
└── VideoProcessor (I/O)
```

**Processing Pipeline**:

1. **Frame Acquisition**: Read frame from video source
2. **Object Detection**: Detect vehicles, persons, traffic lights
3. **Object Tracking**: Match detections to tracked objects
4. **Violation Analysis**: Check each tracked object for violations
5. **Visualization**: Annotate frame with detections and violations
6. **Recording**: Save violations and output video
7. **Statistics**: Update and display statistics

## Configuration

The system is configured via `config.yaml`:

### Model Configuration
```yaml
model:
  name: "yolov8n"  # Model size: n (nano), s (small), m (medium), l (large), x (extra large)
  confidence_threshold: 0.5  # Minimum confidence for detections
  iou_threshold: 0.45  # IoU threshold for NMS
  device: "cuda"  # "cuda" for GPU, "cpu" for CPU
```

### Violation Parameters
Each violation type can be enabled/disabled and configured:

```yaml
violations:
  speeding:
    enabled: true
    speed_limit_kmh: 60  # Speed limit in km/h
    detection_line_y: 0.5  # Detection line position (0-1 relative)
  
  wrong_way:
    enabled: true
    expected_direction: "down"  # Expected traffic flow: up/down/left/right
  
  no_helmet:
    enabled: true
    confidence_threshold: 0.6
  
  red_light:
    enabled: true
    stop_line_y: 0.7  # Stop line position (0-1 relative)
  
  no_parking:
    enabled: true
    zones: [[100, 200, 400, 600]]  # List of [x1, y1, x2, y2] rectangles
```

### Video Configuration
```yaml
video:
  input_source: 0  # 0 for webcam, or path to video file/stream
  output_dir: "output"  # Output directory
  save_violations: true  # Save violation snapshots
  display_realtime: true  # Show real-time display
  fps_limit: 30  # Maximum FPS
```

## Usage Examples

### Example 1: Basic Detection from Webcam
```python
from src.roadwatch import RoadWatch

# Create and run RoadWatch
roadwatch = RoadWatch(config_path='config.yaml')
roadwatch.run()
```

### Example 2: Process Video File
```python
from src.roadwatch import RoadWatch

# Create RoadWatch instance
roadwatch = RoadWatch(config_path='config.yaml')

# Override video source
roadwatch.video_processor.source = 'traffic_video.mp4'

# Run detection
roadwatch.run()
```

### Example 3: Custom Configuration
```python
from src.roadwatch import RoadWatch

# Load with custom config
roadwatch = RoadWatch(config_path='custom_config.yaml')

# Modify configuration at runtime
roadwatch.config['violations']['speeding']['speed_limit_kmh'] = 80

# Run detection
roadwatch.run()
```

## Calibration

### Speed Detection Calibration

The system needs calibration for accurate speed detection:

1. **Measure Real-World Distance**: Measure a known distance in the camera view (e.g., 30 meters)
2. **Measure Frame Height**: Note the frame height in pixels
3. **Calculate Calibration**: `pixels_per_meter = frame_height / real_world_distance`
4. **Update Code**: Modify the calibration in `violation_detector.py`

Example:
```python
# If frame height is 1080 pixels and represents 30 meters:
pixels_per_meter = 1080 / 30.0  # = 36 pixels per meter
```

### Detection Zone Configuration

To define no-parking zones:

1. **Identify Zone Coordinates**: Use an image viewer to find x, y coordinates
2. **Define Rectangles**: Specify zones as `[x1, y1, x2, y2]`
3. **Update Config**:
```yaml
violations:
  no_parking:
    zones:
      - [100, 200, 400, 600]  # Zone 1
      - [500, 300, 800, 700]  # Zone 2
```

## Performance Optimization

### For Better Speed:
- Use YOLOv8n (nano) model
- Lower confidence threshold slightly
- Reduce frame resolution
- Use CPU if GPU overhead is high
- Disable trajectory visualization

### For Better Accuracy:
- Use YOLOv8m or YOLOv8l model
- Increase confidence threshold
- Calibrate speed detection properly
- Add more specific violation zones
- Use GPU for faster processing

## Extension Points

### Adding New Violation Types

1. **Define Detection Logic**: Add method to `ViolationDetector`
2. **Update Configuration**: Add parameters to `config.yaml`
3. **Integrate in Pipeline**: Call detector in `roadwatch.py`
4. **Add Visualization**: Update drawing utilities

Example:
```python
def detect_seat_belt_violation(self, object_id, bbox, frame):
    """Detect seat belt violation"""
    # Implementation here
    pass
```

### Custom Object Detection

To detect custom objects:

1. **Train Custom Model**: Train YOLOv8 on your dataset
2. **Update Class Names**: Modify `COCO_CLASSES` in `object_detector.py`
3. **Load Custom Weights**: Update model path in config

### Integration with External Systems

The system can be integrated with:
- Database for violation logging
- Alert systems for real-time notifications
- Web dashboard for monitoring
- Mobile apps for enforcement

Example:
```python
def on_violation_detected(self, violation_type, object_id, bbox, frame):
    """Callback for violation events"""
    # Send to database
    # Trigger alert
    # Update dashboard
    pass
```

## Testing

### Unit Testing

Test individual components:
```bash
python -m pytest tests/
```

### Integration Testing

Test full pipeline:
```bash
python examples/test_detection.py
```

### Manual Testing

1. **Test Detection**: Run on known video with expected violations
2. **Verify Accuracy**: Check detection rates and false positives
3. **Calibrate**: Adjust thresholds and parameters
4. **Validate**: Ensure system meets requirements

## Deployment

### Production Deployment Checklist:

- [ ] Calibrate speed detection for each camera
- [ ] Define detection zones for each location
- [ ] Test on representative video samples
- [ ] Set appropriate confidence thresholds
- [ ] Configure logging and monitoring
- [ ] Set up violation storage and alerts
- [ ] Ensure privacy compliance
- [ ] Test fail-safe mechanisms
- [ ] Document camera setup and configuration
- [ ] Train operators on system usage

### Hardware Requirements:

**Minimum**:
- CPU: Intel i5 or equivalent
- RAM: 8GB
- Storage: 100GB for logs and violations
- GPU: Optional (NVIDIA with CUDA support)

**Recommended**:
- CPU: Intel i7 or equivalent
- RAM: 16GB
- Storage: 500GB SSD
- GPU: NVIDIA RTX series

## Troubleshooting

### Common Issues:

1. **Low FPS**
   - Solution: Use smaller model, reduce resolution, enable GPU

2. **False Positives**
   - Solution: Increase confidence threshold, adjust violation parameters

3. **Missed Detections**
   - Solution: Lower confidence threshold, use larger model

4. **Incorrect Speed Calculations**
   - Solution: Calibrate pixels_per_meter properly

5. **Memory Issues**
   - Solution: Reduce buffer size, clear old tracking data

## References

- YOLOv8 Documentation: https://docs.ultralytics.com/
- OpenCV Documentation: https://docs.opencv.org/
- PyTorch Documentation: https://pytorch.org/docs/

## Support

For issues and questions:
- GitHub Issues: https://github.com/Keerthanathiruppathi/RoadWatch/issues
- Documentation: README.md
