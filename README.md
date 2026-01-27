# RoadWatch 🚦

**AI-Powered Traffic Violation Detection System**

RoadWatch is an advanced computer vision system that uses machine learning to automatically detect common traffic violations in real-time. It analyzes video footage from CCTV/traffic cameras and identifies rule-breaking activities such as speeding, wrong-way driving, helmet violations, red light running, and illegal parking.

## 🌟 Features

- **Real-time Detection**: Processes video streams in real-time from CCTV cameras or video files
- **Multiple Violation Types**:
  - 🏎️ Speeding detection
  - ⬅️ Wrong-way driving
  - 🪖 No helmet detection (motorcycles)
  - 🚦 Red light violations
  - 🅿️ No parking zone violations
  - 🛣️ Lane violations
- **Object Tracking**: Advanced centroid-based tracking to follow vehicles across frames
- **YOLOv8 Integration**: Uses state-of-the-art YOLOv8 model for object detection
- **Configurable**: Easy-to-configure YAML settings for detection parameters
- **Visual Annotations**: Real-time visualization with bounding boxes, trajectories, and violation alerts
- **Violation Recording**: Automatic snapshot saving of detected violations
- **Statistics Dashboard**: Live statistics display showing detection counts and violation summaries

## 📋 Requirements

- Python 3.8+
- OpenCV
- PyTorch
- YOLOv8 (Ultralytics)
- NumPy
- SciPy

## 🚀 Installation

1. **Clone the repository**:
```bash
git clone https://github.com/Keerthanathiruppathi/RoadWatch.git
cd RoadWatch
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download YOLOv8 model** (automatic on first run):
The system will automatically download the YOLOv8n model on first use.

## ⚙️ Configuration

Edit `config.yaml` to customize detection parameters:

```yaml
model:
  name: "yolov8n"  # Model size (n/s/m/l/x)
  confidence_threshold: 0.5
  device: "cuda"  # or "cpu"

violations:
  speeding:
    enabled: true
    speed_limit_kmh: 60
  
  wrong_way:
    enabled: true
    expected_direction: "down"
  
  no_helmet:
    enabled: true
  
  red_light:
    enabled: true
  
  no_parking:
    enabled: true
    zones: []  # Define zones as [[x1,y1,x2,y2], ...]

video:
  input_source: 0  # 0 for webcam, or path to video file
  output_dir: "output"
  save_violations: true
  display_realtime: true
```

## 💻 Usage

### Basic Usage (Webcam)

```bash
python examples/run_detection.py
```

### Process Video File

```bash
python examples/run_video.py path/to/video.mp4
```

### Using as Python Module

```python
from src.roadwatch import RoadWatch

# Create RoadWatch instance
roadwatch = RoadWatch(config_path='config.yaml')

# Run detection
roadwatch.run()
```

### Advanced Usage

```bash
# Run with custom config
python -m src.roadwatch --config custom_config.yaml

# Process specific video source
python -m src.roadwatch --source rtsp://camera-ip/stream
```

## 📁 Project Structure

```
RoadWatch/
├── config.yaml                 # Main configuration file
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── src/
│   ├── __init__.py
│   ├── roadwatch.py           # Main system integration
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── object_detector.py     # YOLOv8 object detection
│   │   └── violation_detector.py  # Violation detection logic
│   └── utils/
│       ├── __init__.py
│       ├── tracker.py             # Object tracking
│       ├── video_processor.py     # Video I/O handling
│       └── drawing.py             # Visualization utilities
├── examples/
│   ├── run_detection.py       # Quick start script
│   ├── run_video.py          # Video file processor
│   └── test_detection.py     # Detection testing
├── output/                    # Output videos and violations
├── logs/                      # System logs
└── models/                    # Model files (auto-downloaded)
```

## 🎯 How It Works

1. **Video Input**: Captures frames from webcam or video file
2. **Object Detection**: Uses YOLOv8 to detect vehicles, persons, and traffic elements
3. **Object Tracking**: Tracks detected objects across frames using centroid tracking
4. **Violation Detection**: Analyzes tracked objects for various violations:
   - Calculates speed from frame-to-frame displacement
   - Detects movement direction for wrong-way detection
   - Analyzes head regions for helmet detection
   - Checks traffic light status and vehicle positions
   - Monitors no-parking zones for stationary vehicles
5. **Visualization**: Annotates frames with bounding boxes, violations, and statistics
6. **Recording**: Saves violation snapshots and processed video

## 🔧 Customization

### Adding No-Parking Zones

Edit `config.yaml` and add zone coordinates:

```yaml
violations:
  no_parking:
    enabled: true
    zones: 
      - [100, 200, 400, 600]  # [x1, y1, x2, y2]
      - [500, 300, 800, 700]
```

### Adjusting Detection Lines

Configure detection lines for speed or red light detection:

```yaml
violations:
  speeding:
    detection_line_y: 0.6  # 60% down the frame (0.0-1.0)
  
  red_light:
    stop_line_y: 0.7  # 70% down the frame
```

### Changing Model Size

For better accuracy (but slower):
```yaml
model:
  name: "yolov8m"  # or yolov8l, yolov8x
```

For faster processing:
```yaml
model:
  name: "yolov8n"  # nano (fastest)
```

## 📊 Output

- **Processed Video**: Saved in `output/roadwatch_YYYYMMDD_HHMMSS.mp4`
- **Violation Snapshots**: Saved in `output/violations/`
- **Logs**: System logs in `logs/roadwatch.log`

## 🛠️ Troubleshooting

### CUDA Out of Memory
```yaml
model:
  device: "cpu"  # Switch to CPU
```

### Low FPS
- Use smaller model: `yolov8n`
- Reduce video resolution
- Disable trajectory visualization

### False Detections
- Increase confidence threshold
- Adjust IOU threshold
- Fine-tune violation parameters

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- **YOLOv8** by Ultralytics for object detection
- **OpenCV** for computer vision functionality
- **PyTorch** for deep learning framework

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Note**: This system is designed for educational and research purposes. For production deployment in traffic enforcement, please ensure compliance with local regulations and privacy laws.
