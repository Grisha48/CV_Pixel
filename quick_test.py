#!/usr/bin/env python3
"""
Quick test script for the fixed pipeline
Tests that all components work without errors
"""
import sys
import torch
import numpy as np
import cv2
from pathlib import Path

def test_imports():
    """Test that all modules can be imported"""
    print("Testing imports...")
    try:
        from face_detector import FaceDetector
        from byte_tracker import ByteTracker
        from head_pose_estimator import HeadPoseEstimator
        from pipeline import GazeTrackingPipeline
        print("✓ All modules imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_components():
    """Test individual components"""
    print("\nTesting components...")
    
    # Check CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")
    
    # Test face detector
    try:
        from face_detector import FaceDetector
        detector = FaceDetector(device=device)
        
        # Test with dummy image
        test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        boxes, scores = detector.detect_faces(test_img)
        print("✓ Face detector works")
    except Exception as e:
        print(f"✗ Face detector error: {e}")
        return False
    
    # Test tracker
    try:
        from byte_tracker import ByteTracker
        tracker = ByteTracker()
        
        # Test with dummy detections
        boxes = np.array([[100, 100, 200, 200], [300, 300, 400, 400]])
        scores = np.array([0.9, 0.8])
        tracks = tracker.update(boxes, scores)
        print("✓ Tracker works")
    except Exception as e:
        print(f"✗ Tracker error: {e}")
        return False
    
    # Test head pose estimator
    try:
        from head_pose_estimator import HeadPoseEstimator
        estimator = HeadPoseEstimator(device=device, use_pretrained=True)
        
        # Test with dummy face image
        face_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        yaw, pitch, roll = estimator.estimate_pose(face_img)
        print(f"✓ Head pose estimator works (yaw={yaw:.1f}, pitch={pitch:.1f}, roll={roll:.1f})")
    except Exception as e:
        print(f"✗ Head pose estimator error: {e}")
        return False
    
    return True

def test_mini_pipeline():
    """Test processing a small synthetic video"""
    print("\nTesting mini pipeline...")
    
    try:
        from pipeline import GazeTrackingPipeline
        
        # Create tiny test video
        video_path = "test_mini.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(video_path, fourcc, 10, (320, 240))
        
        # Generate 10 frames
        for i in range(10):
            frame = np.ones((240, 320, 3), dtype=np.uint8) * 50
            # Add white rectangle (simulating face)
            cv2.rectangle(frame, (140, 100), (180, 140), (255, 255, 255), -1)
            writer.write(frame)
        
        writer.release()
        
        # Process video
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        pipeline = GazeTrackingPipeline(device=device, batch_size=2)
        
        metrics = pipeline.process_video(
            video_path,
            "test_output.mp4",
            save_visualization=False,
            show_progress=False
        )
        
        print(f"✓ Mini pipeline processed {metrics.total_frames} frames")
        print(f"  Processing FPS: {metrics.processing_fps:.1f}")
        
        # Cleanup
        Path(video_path).unlink(missing_ok=True)
        Path("test_output.mp4").unlink(missing_ok=True)
        
        return True
        
    except Exception as e:
        print(f"✗ Mini pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("="*50)
    print("GAZE TRACKING PIPELINE - QUICK TEST")
    print("="*50)
    
    success = True
    
    # Test imports
    if not test_imports():
        print("\n❌ Import test failed!")
        sys.exit(1)
    
    # Test components
    if not test_components():
        print("\n⚠️ Component test failed - check model downloads")
        success = False
    
    # Test mini pipeline
    if not test_mini_pipeline():
        print("\n⚠️ Pipeline test failed")
        success = False
    
    print("\n" + "="*50)
    if success:
        print("✅ All tests passed! Pipeline is ready to use.")
        print("\nRun: python pipeline.py <your_video.mp4>")
    else:
        print("⚠️ Some tests failed. Check the errors above.")
        print("The pipeline may still work with reduced functionality.")
    print("="*50)

if __name__ == "__main__":
    main()
