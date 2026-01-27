# Quick Installation Guide

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git
- Webcam or video file for testing

## Installation Steps

### 1. Clone Repository
```bash
git clone https://github.com/Keerthanathiruppathi/RoadWatch.git
cd RoadWatch
```

### 2. Create Virtual Environment (Recommended)
```bash
# On Linux/Mac
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- opencv-python (Computer vision)
- numpy (Numerical computing)
- torch & torchvision (Deep learning)
- ultralytics (YOLOv8)
- scipy (Scientific computing)
- pyyaml (Configuration)
- matplotlib (Visualization)
- Pillow (Image processing)

### 4. Verify Installation
```bash
python -c "import cv2, torch, ultralytics; print('✓ All dependencies installed')"
```

### 5. Download YOLOv8 Model (Automatic)
The model will download automatically on first run, or manually:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

## Quick Start

### Run with Webcam
```bash
python examples/run_detection.py
```

### Run with Video File
```bash
python examples/run_video.py path/to/video.mp4
```

### Run as Module
```bash
python -m src.roadwatch --config config.yaml
```

## GPU Support (Optional but Recommended)

### For NVIDIA GPU:
```bash
# Check if CUDA is available
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# If CUDA is available, update config.yaml:
# model:
#   device: "cuda"
```

### Install CUDA-enabled PyTorch:
```bash
# Visit: https://pytorch.org/get-started/locally/
# Select your OS, package manager, and CUDA version
# Example for CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Troubleshooting

### Issue: "ModuleNotFoundError"
**Solution**: Install missing package
```bash
pip install <package-name>
```

### Issue: "CUDA out of memory"
**Solution**: Use CPU or smaller model
```yaml
model:
  name: "yolov8n"  # Use nano model
  device: "cpu"     # Use CPU
```

### Issue: "Cannot open camera"
**Solution**: 
- Check camera permissions
- Try different camera index (0, 1, 2)
- Use video file instead

### Issue: Low FPS
**Solution**:
- Use GPU if available
- Use smaller model (yolov8n)
- Reduce video resolution
- Close other applications

## Configuration

Edit `config.yaml` before running:

```yaml
model:
  name: "yolov8n"          # Model size
  confidence_threshold: 0.5 # Detection confidence
  device: "cpu"            # "cpu" or "cuda"

video:
  input_source: 0          # 0 for webcam, or "path/to/video.mp4"
  output_dir: "output"     # Output directory
  save_violations: true    # Save violation snapshots
  display_realtime: true   # Show live display

violations:
  speeding:
    enabled: true
    speed_limit_kmh: 60
  wrong_way:
    enabled: true
  no_helmet:
    enabled: true
  red_light:
    enabled: true
  no_parking:
    enabled: true
```

## Next Steps

1. **Read Documentation**: See README.md for detailed usage
2. **Review Architecture**: See ARCHITECTURE.md for system design
3. **Customize Configuration**: Edit config.yaml for your needs
4. **Test System**: Run examples to verify functionality
5. **Calibrate**: Adjust detection parameters for your setup

## Support

- Documentation: README.md, ARCHITECTURE.md
- Issues: https://github.com/Keerthanathiruppathi/RoadWatch/issues
- Examples: See `examples/` directory

## License

MIT License - See LICENSE file for details
