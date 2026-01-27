# YOLOv8 Models Directory

This directory stores the YOLOv8 model weights for object detection.

## Automatic Download

The models will be automatically downloaded from Ultralytics when you first run the system.

## Available Models

- **yolov8n.pt**: Nano model (fastest, lowest accuracy) - ~6 MB
- **yolov8s.pt**: Small model (fast, good accuracy) - ~22 MB
- **yolov8m.pt**: Medium model (balanced) - ~52 MB
- **yolov8l.pt**: Large model (slower, high accuracy) - ~87 MB
- **yolov8x.pt**: Extra large model (slowest, highest accuracy) - ~136 MB

## Configuration

Select the model in `config.yaml`:

```yaml
model:
  name: "yolov8n"  # Change to yolov8s, yolov8m, yolov8l, or yolov8x
```

## Manual Download

If automatic download fails, manually download from:
https://github.com/ultralytics/assets/releases/

Place the `.pt` files in this directory.

## Custom Models

To use a custom trained model:
1. Place your model file in this directory
2. Update the model name in config.yaml
3. Update class names in `src/detectors/object_detector.py` if needed
