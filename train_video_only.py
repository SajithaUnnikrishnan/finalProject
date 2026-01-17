"""
EmotionAI Video-Only Training Script (PyTorch)
- Dedicated script for Video Model (Audio untouched)
- Dataset: RAVDESS Video (Real Human Faces)
- Model: MobileNetV2 (Pretrained)
- Target: High Accuracy (>90%) on GPU

Usage: python train_video_only.py
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from tqdm import tqdm
import cv2
import numpy as np
import requests
import zipfile

# --- Configuration ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'datasets', 'ravdess_video')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
HAAR_PATH = os.path.join(BASE_DIR, 'assets', 'haarcascade_frontalface_default.xml')

EMOTIONS = ['angry', 'calm', 'happy', 'neutral', 'sad']
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
NUM_CLASSES = 5

# Correction: RAVDESS codes
# 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry
RAVDESS_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry'
}

def download_ravdess_video():
    """Download RAVDESS Video Speech dataset."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Check if files exist
    existing_files = [f for r, d, fs in os.walk(DATA_DIR) for f in fs if f.endswith('.mp4')]
    if len(existing_files) > 100:
        print(f"✅ RAVDESS Video dataset found ({len(existing_files)} files)")
        return

    print("📥 Downloading RAVDESS Video Dataset (Speech)...")
    url = "https://zenodo.org/records/1188976/files/Video_Speech_Actor_01-24.zip?download=1"
    zip_path = os.path.join(DATA_DIR, "ravdess_video.zip")
    
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}

    try:
        r = requests.get(url, stream=True, headers=headers)
        if r.status_code != 200:
            print(f"❌ Server returned status: {r.status_code}")
            sys.exit(1)
            
        total_size = int(r.headers.get('content-length', 0))
        
        if total_size < 10000 and total_size > 0:
            print(f"❌ File too small ({total_size} bytes). Likely an error page.")
            print(r.text)
            sys.exit(1)
        
        with open(zip_path, 'wb') as f, tqdm(
            desc="Downloading",
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in r.iter_content(chunk_size=8192):
                size = f.write(data)
                bar.update(size)
                
        print("\n📦 Extracting...")
        if not zipfile.is_zipfile(zip_path):
             print("❌ Downloaded file is not a valid ZIP.")
             # Check first few bytes
             with open(zip_path, 'rb') as f: print(f.read(100))
             sys.exit(1)

        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(DATA_DIR)
        os.remove(zip_path)
        print("✅ Download Complete")
        
    except Exception as e:
        print(f"❌ Download failed: {e}")
        sys.exit(1)

class RavdessFaceDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.labels = []
        self.transform = transform
        
        # Face detector
        if not os.path.exists(HAAR_PATH):
             print(f"❌ Haar cascade not found at: {HAAR_PATH}")
             sys.exit(1)
        face_cascade = cv2.CascadeClassifier(HAAR_PATH)
        
        print("\n📸 Processing Videos & Extracting Faces...")
        video_files = [os.path.join(r, f) for r, d, fs in os.walk(root_dir) for f in fs if f.endswith('.mp4')]
        
        # Filter only target emotions
        target_videos = []
        for v in video_files:
            fname = os.path.basename(v)
            parts = fname.split('-')
            if len(parts) >= 3:
                code = parts[2]
                if code in RAVDESS_MAP:
                    target_videos.append((v, RAVDESS_MAP[code]))
        
        print(f"   Found {len(target_videos)} relevant video files")
        
        # Extract frames
        faces_count = 0
        for video_path, emotion in tqdm(target_videos, desc="Extracting Faces"):
            idx = EMOTION_TO_IDX[emotion]
            cap = cv2.VideoCapture(video_path)
            
            # Sample every 15th frame (approx 2 frames per second) to get variety
            count = 0
            while True:
                ret, frame = cap.read()
                if not ret: break
                
                if count % 10 == 0: # Sample frequency
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
                    
                    if len(faces) > 0:
                        # Get largest face
                        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                        
                        # Add padding
                        p = int(0.2 * w)
                        x = max(0, x - p)
                        y = max(0, y - p)
                        w = min(frame.shape[1] - x, w + 2*p)
                        h = min(frame.shape[0] - y, h + 2*p)
                        
                        # Crop & Resize
                        face = frame[y:y+h, x:x+w]
                        face = cv2.resize(face, (112, 112))
                        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB) # Convert to RGB for model
                        
                        self.samples.append(face)
                        self.labels.append(idx)
                        faces_count += 1
                        
                count += 1
            cap.release()
            
        print(f"   Collected {len(self.samples)} face images")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img = self.samples[idx]
        label = self.labels[idx]
        
        if self.transform:
            img = self.transform(img)
        else:
            img = torch.tensor(img).permute(2, 0, 1).float() / 255.0
            
        return img, label

def train_video_model():
    print("="*60)
    print("🎥 Video Emotion Model Training")
    print(f"   Device: {DEVICE}")
    print("="*60)
    
    # 1. Prepare Data
    download_ravdess_video()
    
    # Augmentation
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(), # Converts to (C, H, W) and [0, 1]
    ])
    
    dataset = RavdessFaceDataset(DATA_DIR, transform=train_transform)
    
    if len(dataset) == 0:
        print("❌ No data found! Check dataset download.")
        return

    # Split
    train_size = int(0.85 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    
    # 2. Model (MobileNetV2)
    print("\n🏗️ Building MobileNetV2...")
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    # Modify classifier
    model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
    model = model.to(DEVICE)
    
    # 3. Training Loop
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4) # Lower LR for finetuning
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, verbose=True)
    
    epochs = 25
    best_acc = 0.0
    
    print(f"\n🚀 Training for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            X, y = X.to(DEVICE), y.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, pred = torch.max(outputs, 1)
            train_correct += (pred == y).sum().item()
            
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        with torch.no_grad():
            for X, y in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                X, y = X.to(DEVICE), y.to(DEVICE)
                outputs = model(X)
                loss = criterion(outputs, y)
                val_loss += loss.item()
                _, pred = torch.max(outputs, 1)
                val_correct += (pred == y).sum().item()
        
        train_acc = train_correct / len(train_ds)
        val_acc = val_correct / len(val_ds)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"   Results: Train Acc: {train_acc:.2%} | Val Acc: {val_acc:.2%}")
        
        scheduler.step(avg_val_loss)
        
        # Save Best
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join(MODELS_DIR, 'video_model_torch.pth')
            torch.save(model.state_dict(), save_path)
            print(f"   🏆 New Best! Saved to {save_path}")
            
        if val_acc > 0.96:
            print("   ✅ High accuracy reached! Stopping early.")
            break

    print("\n✅ Training Complete.")

if __name__ == "__main__":
    train_video_model()
