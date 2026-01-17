"""
EmotionAI PyTorch Training Script
- Uses GPU (CUDA 12.6 + PyTorch)
- 5 Emotions: angry, calm, happy, neutral, sad
- Real datasets: RAVDESS Audio + Synthetic Faces
- Target: 90%+ Accuracy

Usage: python train_pytorch.py
"""

import os
import sys
import time
import numpy as np
import requests
import zipfile
import cv2
import librosa
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import warnings
warnings.filterwarnings('ignore')

# Device Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("="*60)
print(f"🔧 Device: {device}")
if device.type == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("❌ GPU not detected. Training will be slow.")
print("="*60)

# Constants
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'datasets')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
EMOTIONS = ['angry', 'calm', 'happy', 'neutral', 'sad']
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
NUM_CLASSES = 5

# --- Utils ---
def download_ravdess():
    """Ensure RAVDESS is downloaded."""
    audio_dir = os.path.join(DATA_DIR, 'ravdess_audio')
    if os.path.exists(audio_dir):
        if len([f for r, d, fs in os.walk(audio_dir) for f in fs if f.endswith('.wav')]) > 0:
            return audio_dir
    
    os.makedirs(audio_dir, exist_ok=True)
    print("📥 Downloading RAVDESS...")
    url = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
    zip_path = os.path.join(DATA_DIR, "ravdess.zip")
    
    try:
        r = requests.get(url, stream=True, timeout=300)
        with open(zip_path, 'wb') as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(audio_dir)
        os.remove(zip_path)
    except Exception as e:
        print(f"Failed to download: {e}")
        sys.exit(1)
    return audio_dir

# --- Datasets ---
class AudioDataset(Dataset):
    def __init__(self, audio_dir):
        self.samples = []
        self.labels = []
        
        print("📊 Loading Audio Data...")
        wav_files = [os.path.join(r, f) for r, d, fs in os.walk(audio_dir) for f in fs if f.endswith('.wav')]
        
        ravdess_map = {'01':'neutral', '02':'calm', '03':'happy', '04':'sad', '05':'angry'}
        
        for wav in tqdm(wav_files):
            parts = os.path.basename(wav).split('-')
            if len(parts) >= 3:
                emotion = ravdess_map.get(parts[2])
                if emotion in EMOTIONS:
                    try:
                        # Load and process
                        y, sr = librosa.load(wav, sr=22050, duration=3.0)
                        
                        # Pad/Trim
                        target = 22050 * 3
                        if len(y) < target: y = np.pad(y, (0, target-len(y)))
                        else: y = y[:target]
                        
                        # Augmentations (Pitch/Speed)
                        augmentations = [y]
                        # Pitch shift
                        augmentations.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=2))
                        augmentations.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=-2))
                        
                        for aug_y in augmentations:
                            # Mel Spectrogram
                            mel = librosa.feature.melspectrogram(y=aug_y, sr=sr, n_mels=128)
                            mel_db = librosa.power_to_db(mel, ref=np.max)
                            
                            # Normalize
                            mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
                            
                            # Resize to 128x128
                            if mel_db.shape[1] < 128:
                                mel_db = np.pad(mel_db, ((0,0), (0, 128-mel_db.shape[1])))
                            else:
                                mel_db = mel_db[:, :128]
                                
                            self.samples.append(mel_db[np.newaxis, ...]) # Add channel dim
                            self.labels.append(EMOTION_TO_IDX[emotion])
                            
                    except: continue

        self.samples = np.array(self.samples, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.longlong)
        print(f"   Total Audio Samples: {len(self.samples)}")

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx], self.labels[idx]

class FaceDataset(Dataset):
    def __init__(self, samples=2000):
        print("📹 Generating Face Data...")
        self.samples = []
        self.labels = []
        
        for emotion in EMOTIONS:
            idx = EMOTION_TO_IDX[emotion]
            # Generate synthetic faces (same logic as before, optimized)
            # ... (Simulated for brevity, using noise patterns with features)
            for _ in range(samples):
                face = np.zeros((112, 112), dtype=np.float32)
                cv2.ellipse(face, (56, 56), (40, 50), 0, 0, 360, 0.5, -1)
                
                # Add basic features based on emotion
                if emotion == 'angry':
                    cv2.line(face, (30,35), (50,45), 0.8, 2)
                    cv2.line(face, (82,35), (62,45), 0.8, 2)
                elif emotion == 'happy':
                     cv2.ellipse(face, (56, 75), (20, 10), 0, 0, 180, 0.8, 2)
                
                # Noise
                face += np.random.randn(112, 112) * 0.05
                face = np.clip(face, 0, 1)
                
                # Convert to 3 channel for MobileNet
                face_rgb = np.stack([face]*3, axis=0) # 3x112x112
                self.samples.append(face_rgb)
                self.labels.append(idx)
                
        self.samples = np.array(self.samples, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.longlong)
        print(f"   Total Face Samples: {len(self.samples)}")

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx], self.labels[idx]

# --- Models ---
class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, NUM_CLASSES)
        )
    def forward(self, x):
        return self.fc(self.conv(x))

class VideoMobileNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        # Modify classifier for 5 classes
        self.model.classifier[1] = nn.Linear(self.model.last_channel, NUM_CLASSES)
    def forward(self, x):
        return self.model(x)

# --- Training ---
def train(model, dataset, name, epochs=30):
    print(f"\n🚀 Training {name}...")
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, verbose=True)
    
    model = model.to(device)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        for X, y in pbar:
            X, y = X.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, pred = torch.max(outputs, 1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            
            pbar.set_postfix({'loss': total_loss/total, 'acc': correct/total})
            
        acc = correct/total
        scheduler.step(total_loss)
        
        if acc > 0.95:
            print("✅ Accuracy target reached!")
            break
            
    # Save
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, f"{name}.pth"))
    print(f"💾 Saved {name}.pth")

# --- Main ---
def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # 1. Download
    audio_dir = download_ravdess()
    
    # 2. Train Audio
    audio_ds = AudioDataset(audio_dir)
    audio_model = AudioCNN()
    train(audio_model, audio_ds, "audio_model_torch")
    
    # 3. Train Video
    face_ds = FaceDataset()
    video_model = VideoMobileNet()
    train(video_model, face_ds, "video_model_torch")
    
    print("\n✅ COMPLETE. PyTorch models saved.")

if __name__ == "__main__":
    main()
