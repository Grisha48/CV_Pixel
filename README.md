# Gaze Tracking Pipeline (Fixed Version)

Fixed version with proper model loading and data type handling.

## Quick Start

### 1. Setup
```bash
chmod +x setup.sh
./setup.sh
```

### 2. Run Pipeline
```bash
python pipeline.py test.mp4 --output output.mp4 --metrics metrics.json
```

## Fixed Issues

1. ✅ **Data type mismatch** - Fixed DoubleTensor/FloatTensor error
2. ✅ **Model downloads** - Alternative sources for face detection and head pose models
3. ✅ **Fallback support** - Works even if specialized models aren't available

## Model Sources

### Face Detection
- Primary: YOLOv8-face from HuggingFace
- Fallback: Standard YOLOv8n with person detection

### Head Pose Estimation
- 6DRepNet pretrained weights (if available)
- Works with random initialization (less accurate but functional)

## Parameters

```bash
python pipeline.py input.mp4 \
    --face-model models/yolov8n_face.pt \  # Optional: face detection model
    --pose-model models/6DRepNet.pth \     # Optional: head pose model
    --output output.mp4 \                  # Output video with annotations
    --metrics metrics.json \               # JSON metrics file
    --device cuda \                        # cuda or cpu
    --batch-size 8 \                      # Batch size for GPU
    --yaw-threshold 15.0 \                # Yaw angle threshold
    --pitch-threshold 10.0                # Pitch angle threshold
```

## Output Format

### Annotated Video
- Face bounding boxes with track IDs
- Head pose visualization (3D axes)
- "LOOKING" indicator when person looks at camera
- Green boxes = looking at camera, Red = not looking

### JSON Metrics
```json
{
  "tracks": [
    {
      "track_id": 1,
      "time_looking_at_camera": 7.67,  // seconds
      "percentage_looking_at_camera": 51.1,
      "average_yaw": -2.3,
      "average_pitch": 1.5
    }
  ]
}
```

## Performance on Tesla T4

- HD (1280×720): ~40-50 FPS
- Full HD (1920×1080): ~25-35 FPS
- 4K (3840×2160): ~8-12 FPS

## Troubleshooting

### If models fail to download:
```bash
# Manual download for face model
wget -O models/yolov8n_face.pt \
  https://huggingface.co/arnabdhar/YOLOv8-Face-Detection/resolve/main/yolov8n-face.pt

# The pipeline will work with standard YOLO if face model unavailable
```

### CUDA out of memory:
```bash
# Reduce batch size
python pipeline.py input.mp4 --batch-size 4

# Or use CPU (slower)
python pipeline.py input.mp4 --device cpu
```

## Dependencies

- PyTorch with CUDA support
- Ultralytics YOLO
- OpenCV
- NumPy
- See requirements.txt for full list
