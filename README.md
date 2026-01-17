# EmotionAI - Emotion Recognition System

A sophisticated multimodal emotion recognition web application that analyzes facial expressions and voice patterns to identify human emotions using deep learning.

## 🎯 Features

- **Multimodal Analysis**: Combines video (facial expression) and audio (voice pattern) analysis for accurate emotion detection
- **7 Emotion Classes**: Detects Angry, Calm, Disgust, Fearful, Happy, Neutral, and Sad emotions
- **Modern Web Interface**: Beautiful, responsive UI with glassmorphism design
- **Offline Capable**: All processing happens locally - no external API calls required
- **Privacy-First**: Uploaded files are immediately deleted after processing

## 🛠️ Technology Stack

- **Backend**: Python, Flask
- **Deep Learning**: TensorFlow, Keras
- **Computer Vision**: OpenCV (face detection)
- **Audio Processing**: Librosa (speech analysis)
- **Frontend**: HTML5, CSS3, JavaScript

## 📁 Project Structure

```
EmotionAI/
├── app/
│   ├── __init__.py           # Flask app factory
│   ├── config.py             # Configuration settings
│   ├── routes.py             # API endpoints
│   ├── models/
│   │   ├── __init__.py
│   │   └── emotion_model.py  # Emotion recognition model
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── video_processor.py # Video/face processing
│   │   └── audio_processor.py # Audio feature extraction
│   ├── static/
│   │   ├── css/styles.css    # Application styles
│   │   └── js/main.js        # Frontend logic
│   ├── templates/
│   │   ├── index.html        # Main page
│   │   └── about.html        # About page
│   └── uploads/              # Temporary upload folder
├── models/
│   ├── video_model.h5        # Trained video model
│   └── audio_model.h5        # Trained audio model
├── assets/
│   └── haarcascade_frontalface_default.xml  # Face detection
├── requirements.txt          # Python dependencies
├── run.py                    # Application entry point
└── README.md                 # This file
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup Steps

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python run.py
   ```

4. **Access the web interface**:
   Open your browser and navigate to `http://127.0.0.1:5000`

## 💡 Usage

1. **Upload a File**: Drag and drop or click to upload a video (MP4, AVI, MOV, MKV) or audio file (WAV, MP3)

2. **Select Analysis Mode**:
   - **Video + Audio**: Full multimodal analysis (recommended)
   - **Video Only**: Analyze facial expressions only
   - **Audio Only**: Analyze voice patterns only

3. **Analyze**: Click the "Analyze Emotions" button

4. **View Results**: See the detected emotion with confidence score and probability breakdown

## 🔧 Configuration

You can configure the application using environment variables:

```bash
# Flask settings
FLASK_DEBUG=True          # Enable debug mode
FLASK_HOST=127.0.0.1      # Server host
FLASK_PORT=5000           # Server port
```

## 📊 Model Information

### Video Model (Facial Expression Recognition)
- **Architecture**: Deep Convolutional Neural Network (DCNN)
- **Input**: 112x112 grayscale face images
- **Training Data**: RAVDESS dataset

### Audio Model (Speech Emotion Recognition)
- **Architecture**: 2D CNN with Mel Spectrogram input
- **Features**: MFCCs, Chroma, Mel Spectrogram
- **Training Data**: RAVDESS audio dataset

## 🔒 Privacy & Security

- All processing is done locally on your machine
- Uploaded files are deleted immediately after analysis
- No data is stored or transmitted to external servers

## 📋 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main application page |
| `/about` | GET | About page |
| `/analyze` | POST | Analyze uploaded file |
| `/health` | GET | Health check endpoint |
| `/emotions` | GET | Get emotion information |

## 🙏 Credits

Developed with ❤️ using Python and TensorFlow

---

© 2024 EmotionAI. All rights reserved.
