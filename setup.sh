#!/bin/bash
# ============================================================================
# Setup script for Gaze Tracking Pipeline
# Fixed version without UTF-8 symbols
# ============================================================================

echo "========================================="
echo "Gaze Tracking Pipeline Setup (Fixed)"
echo "========================================="

# Check for CUDA
echo ""
echo "Checking CUDA installation..."
if command -v nvidia-smi &> /dev/null; then
    echo "[OK] CUDA found"
    nvidia-smi --query-gpu=name,memory.total --format=csv
else
    echo "[WARNING] CUDA not found. Will use CPU (slower performance)"
fi

# Create directories
echo ""
echo "Creating directories..."
mkdir -p models
mkdir -p output
mkdir -p test_videos
echo "[OK] Directories created"

# Check Python version
echo ""
echo "Checking Python version..."
python --version
echo ""

# Install Python dependencies
echo "Installing Python dependencies..."
echo "[INFO] This may take several minutes..."
echo ""

# Check if requirements.txt exists
if [ ! -f "requirements.txt" ]; then
    echo "[ERROR] requirements.txt not found!"
    echo "Please ensure requirements.txt is in the current directory"
    exit 1
fi

# Install PyTorch with CUDA first
echo "[INFO] Installing PyTorch with CUDA support..."
echo "If you have CUDA 11.8, this will install compatible PyTorch"
echo "For CUDA 12.1+, please manually install: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
echo ""

# Try to detect CUDA version
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9]+\.[0-9]+")
    echo "[INFO] Detected CUDA version: $CUDA_VERSION"
    
    if [[ "$CUDA_VERSION" == 12.* ]]; then
        echo "[INFO] Installing PyTorch for CUDA 12.1..."
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    else
        echo "[INFO] Installing PyTorch for CUDA 11.8..."
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    fi
else
    echo "[INFO] Installing PyTorch for CPU..."
    pip install torch torchvision
fi

echo ""
echo "[INFO] Installing remaining dependencies..."
pip install -r requirements.txt

echo ""
echo "[OK] Python dependencies installed"

# Download YOLO face model from HuggingFace
echo ""
echo "Downloading YOLO face detection model..."
if [ ! -f "models/yolov8n_face.pt" ]; then
    echo "[INFO] Downloading from HuggingFace..."
    
    # Try multiple sources
    wget -q --show-progress -O models/yolov8n_face.pt \
        https://huggingface.co/arnabdhar/YOLOv8-Face-Detection/resolve/main/yolov8n-face.pt \
        2>/dev/null || \
    wget -q --show-progress -O models/yolov8n_face.pt \
        https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n.pt \
        2>/dev/null || \
    echo "[WARNING] Failed to download face model, will use standard YOLO"
    
    if [ -f "models/yolov8n_face.pt" ] && [ -s "models/yolov8n_face.pt" ]; then
        echo "[OK] YOLO face model downloaded"
    else
        echo "[WARNING] Using standard YOLO model as fallback"
        rm -f models/yolov8n_face.pt 2>/dev/null
    fi
else
    echo "[OK] YOLO face model already exists"
fi

# Download standard YOLOv8n as backup
echo ""
echo "Ensuring standard YOLOv8n is available as backup..."
python -c "from ultralytics import YOLO; model = YOLO('yolov8n.pt'); print('[OK] YOLOv8n model ready')" 2>/dev/null || \
echo "[WARNING] Could not download YOLOv8n"

# Check 6DRepNet (weights auto-download on first run)
echo ""
echo "Checking 6DRepNet installation..."
python -c "from sixdrepnet import SixDRepNet; print('[OK] 6DRepNet installed, weights will auto-download on first use')" 2>/dev/null || \
echo "[WARNING] 6DRepNet not properly installed"

# Check DeepFace
echo ""
echo "Checking DeepFace installation..."
python -c "from deepface import DeepFace; print('[OK] DeepFace installed')" 2>/dev/null || \
echo "[WARNING] DeepFace not properly installed"

echo ""
echo "========================================="
echo "Setup completed!"
echo "========================================="
echo ""
echo "Usage:"
echo "  python pipeline.py <input_video.mp4> --output output.mp4 --metrics metrics.json"
echo ""
echo "With downloaded models:"
echo "  python pipeline.py <input_video.mp4> \\"
echo "    --face-model models/yolov8n_face.pt \\"
echo "    --output output.mp4 \\"
echo "    --metrics metrics.json \\"
echo "    --device cuda"
echo ""
echo "Run test installation:"
echo "  python test_installation.py"
echo ""
echo "Note: First run will be slower as models download weights"
