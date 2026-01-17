"""
Emotion Recognition Test Script (PyTorch Version).
Verifies:
1. Model loading (Video + Audio)
2. Processor initialization
3. Inference on dummy inputs
"""

import os
import sys
import numpy as np
import torch
import cv2
import librosa

# Add app to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.models.emotion_model import EmotionRecognizer

def test_system():
    print("="*60)
    print("🧪 Testing Emotion Recognition Models (PyTorch)")
    print("="*60)

    # 1. Paths
    models_dir = os.path.join(os.path.abspath('.'), 'models')
    video_path = os.path.join(models_dir, 'video_model_torch.pth')
    audio_path = os.path.join(models_dir, 'audio_model_torch.pth')
    
    # 2. Load EmotionRecognizer
    print("\n[1] Loading Models...")
    try:
        er = EmotionRecognizer(video_path, audio_path)
        if er.video_model is None or er.audio_model is None:
            print("❌ Failed to load one or both models.")
            # Check if files exist
            if not os.path.exists(video_path): print(f"   Missing: {video_path}")
            if not os.path.exists(audio_path): print(f"   Missing: {audio_path}")
            return
        print(f"✅ Models loaded on: {er.device}")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return

    # 3. Test Video Inference
    print("\n[2] Testing Video Inference...")
    try:
        # Create dummy video batch: (Batch=1, Channels=3, Height=112, Width=112)
        # Note: EmotionRecognizer.predict_video handles the (H,W,C) -> (C,H,W) conversion if needed
        # We simulate what VideoProcessor returns: (1, 112, 112, 3) with values 0-1
        dummy_video = np.random.rand(1, 112, 112, 3).astype(np.float32)
        
        # Predict
        pred = er.predict_video(dummy_video)
        
        if pred is not None:
            idx = np.argmax(pred)
            emotion = er.EMOTIONS[idx]
            conf = pred[idx]
            print(f"✅ Video Output: {pred}")
            print(f"   Predicted: {emotion} ({conf:.2%})")
        else:
            print("❌ Video prediction returned None")
    except Exception as e:
        print(f"❌ Video inference failed: {e}")

    # 4. Test Audio Inference
    print("\n[3] Testing Audio Inference...")
    try:
        # Create dummy audio tensor: (1, 1, 128, 128)
        # AudioProcessor returns (1, 1, 128, 128)
        dummy_audio = np.random.rand(1, 1, 128, 128).astype(np.float32)
        
        # Predict
        pred = er.predict_audio(dummy_audio)
        
        if pred is not None:
            idx = np.argmax(pred)
            emotion = er.EMOTIONS[idx]
            conf = pred[idx]
            print(f"✅ Audio Output: {pred}")
            print(f"   Predicted: {emotion} ({conf:.2%})")
        else:
            print("❌ Audio prediction returned None")
    except Exception as e:
        print(f"❌ Audio inference failed: {e}")

    # 5. Multimodal Test
    print("\n[4] Testing Multimodal Inference...")
    try:
        result = er.predict_multimodal(video_frames=dummy_video, audio_features=dummy_audio)
        print(f"✅ Combined Result:")
        print(f"   Emotion: {result['predicted_emotion']} {result['emoji']}")
        print(f"   Confidence: {result['confidence']:.2%}")
    except Exception as e:
        print(f"❌ Multimodal inference failed: {e}")

    print("\n" + "="*60)
    print("Test Complete.")
    print("="*60)

if __name__ == "__main__":
    test_system()
