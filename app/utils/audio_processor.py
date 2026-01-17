"""
Audio Processing Module for Emotion Recognition.
Handles audio feature extraction using librosa.
"""

import numpy as np
import librosa
import os


class AudioProcessor:
    """Processes audio files for speech emotion recognition."""
    
    def __init__(self, sample_rate=48000, scaler=None):
        """
        Initialize the audio processor.
        
        Args:
            sample_rate: Target sample rate for audio
            scaler: Pre-fitted StandardScaler for feature normalization
        """
        self.sample_rate = sample_rate
        self.scaler = scaler
    
    def load_audio(self, file_path):
        """
        Load audio from a file.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Audio signal and sample rate
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        # Load audio with librosa
        audio, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)
        
        return audio, sr
    
    def extract_audio_from_video(self, video_path, output_path=None):
        """
        Extract audio from a video file.
        
        Args:
            video_path: Path to video file
            output_path: Optional path to save extracted audio
            
        Returns:
            Audio signal and sample rate
        """
        try:
            from moviepy.editor import VideoFileClip
            
            video = VideoFileClip(video_path)
            
            if video.audio is None:
                raise ValueError("Video has no audio track")
            
            # Get audio as numpy array
            audio_frames = video.audio.to_soundarray(fps=self.sample_rate)
            
            # Convert stereo to mono if needed
            if len(audio_frames.shape) > 1 and audio_frames.shape[1] > 1:
                audio = np.mean(audio_frames, axis=1)
            else:
                audio = audio_frames.flatten()
            
            video.close()
            
            return audio.astype(np.float32), self.sample_rate
            
        except Exception as e:
            raise ValueError(f"Failed to extract audio from video: {str(e)}")
    
    def extract_features(self, audio, sr):
        features = []
        # MFCC features (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        features.extend(mfccs_mean)
        features.extend(mfccs_std)
        
        # Chroma features
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        chroma_std = np.std(chroma, axis=1)
        features.extend(chroma_mean)
        features.extend(chroma_std)
        
        # Mel spectrogram
        mel = librosa.feature.melspectrogram(y=audio, sr=sr)
        mel_mean = np.mean(mel, axis=1)
        features.extend(mel_mean)
        
        # Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
        contrast_mean = np.mean(contrast, axis=1)
        features.extend(contrast_mean)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        features.append(np.mean(zcr))
        
        # RMS energy
        rms = librosa.feature.rms(y=audio)
        features.append(np.mean(rms))
        
        return np.array(features)
    
    def extract_mel_spectrogram(self, audio, sr, n_mels=128, n_fft=2048, hop_length=512):
        """
        Extract mel spectrogram for 2D model input.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            n_mels: Number of mel bands
            n_fft: FFT window size
            hop_length: Hop length for STFT
            
        Returns:
            Mel spectrogram as 2D array
        """
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio, 
            sr=sr, 
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length
        )
        
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize to 0-1 range
        mel_spec_normalized = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
        
        return mel_spec_normalized
    
    def process_audio(self, file_path, is_video=False):
        """
        Process audio for PyTorch model (Matches training logic exactly).
        """
        try:
            print(f"   [AudioProcessor] Processing: {file_path}")
            
            # 1. Load Audio (Force 22050Hz, 3.0s duration) - EXACT MATCH to Training
            if is_video:
                # Extract using moviepy then load
                from moviepy.editor import VideoFileClip
                import tempfile
                
                print("   [AudioProcessor] Extracting audio from video...")
                try:
                    video = VideoFileClip(file_path)
                    if video.audio is None:
                        print("   [AudioProcessor] No audio track in video.")
                        return None
                        
                    temp_audio = os.path.join(os.path.dirname(file_path), "temp_extract.wav")
                    video.audio.write_audiofile(temp_audio, verbose=False, logger=None)
                    video.close()
                    
                    audio, sr = librosa.load(temp_audio, sr=22050, duration=3.0)
                    os.remove(temp_audio)
                except Exception as e:
                    print(f"   [AudioProcessor] Video extraction error: {e}")
                    return None
            else:
                # Direct load
                audio, sr = librosa.load(file_path, sr=22050, duration=3.0)

            print(f"   [AudioProcessor] Loaded audio: sr={sr}, shape={audio.shape}")

            # 2. Pad/Trim to exact length (22050 * 3 = 66150)
            target_len = int(22050 * 3.0)
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
                
            # 3. Mel Spectrogram
            mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            
            # 4. Normalize (0 to 1)
            norm_mel = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
            
            # 5. Resize/Pad to 128 time steps
            if norm_mel.shape[1] < 128:
                norm_mel = np.pad(norm_mel, ((0,0), (0, 128-norm_mel.shape[1])))
            else:
                norm_mel = norm_mel[:, :128]
            
            # 6. Shape (1, 1, 128, 128)
            mel_tensor = np.expand_dims(norm_mel, axis=0) # Channel
            mel_tensor = np.expand_dims(mel_tensor, axis=0) # Batch
            
            print(f"   [AudioProcessor] Output shape: {mel_tensor.shape}, Range: [{mel_tensor.min():.2f}, {mel_tensor.max():.2f}]")
            
            return mel_tensor.astype(np.float32)

        except Exception as e:
            print(f"   [AudioProcessor] Error: {e}")
            import traceback
            traceback.print_exc()
            return None
