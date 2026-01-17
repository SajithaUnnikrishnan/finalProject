"""
Configuration settings for the Emotion Recognition Application.
"""

import os

class Config:
    """Base configuration class."""
    
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY', 'emotion-recognition-secure-key-2024')
    
    # File upload settings
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'app', 'uploads')
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wav', 'mp3', 'webm'}
    
    # Model paths
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    VIDEO_MODEL_PATH = os.path.join(MODELS_DIR, 'video_model.h5')
    AUDIO_MODEL_PATH = os.path.join(MODELS_DIR, 'audio_model.h5')
    SCALER_PATH = os.path.join(MODELS_DIR, 'audio_scaler.joblib')
    
    # Face detection
    HAAR_CASCADE_PATH = os.path.join(BASE_DIR, 'assets', 'haarcascade_frontalface_default.xml')
    
    # Processing parameters
    VIDEO_HEIGHT = 112
    VIDEO_WIDTH = 112
    AUDIO_SAMPLE_RATE = 48000
    NUM_FRAMES = 32
    
    # Emotion labels
    EMOTIONS = ['angry', 'calm', 'disgust', 'fearful', 'happy', 'neutral', 'sad']


class DevelopmentConfig(Config):
    """Development configuration."""
    DEBUG = True


class ProductionConfig(Config):
    """Production configuration."""
    DEBUG = False


# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}
