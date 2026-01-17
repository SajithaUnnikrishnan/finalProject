"""
Flask Routes for Emotion Recognition Application.
"""

from flask import Blueprint, render_template, request, jsonify, current_app, redirect, url_for, session, flash
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import os
import uuid

main_bp = Blueprint('main', __name__)

# In-memory storage (replace with database in production)
users_db = {}
history_db = [] # List of {user_id, timestamp, filename, emotion, confidence, type}

# Global instances (initialized on first request)
video_processor = None
audio_processor = None
emotion_recognizer = None


def login_required(f):
    """Decorator to require authentication for routes."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('main.login'))
        return f(*args, **kwargs)
    return decorated_function


def get_processors():
    """Initialize processors on first use."""
    global video_processor, audio_processor, emotion_recognizer
    
    if video_processor is None:
        from app.utils.video_processor import VideoProcessor
        from app.utils.audio_processor import AudioProcessor
        from app.models.emotion_model import EmotionRecognizer
        
        # Get paths from config
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # Assets in root/assets
        haar_path = os.path.join(base_dir, 'assets', 'haarcascade_frontalface_default.xml')
        video_model_path = os.path.join(base_dir, 'models', 'video_model_torch.pth')
        audio_model_path = os.path.join(base_dir, 'models', 'audio_model_torch.pth')
        
        # Initialize processors
        try:
            video_processor = VideoProcessor(haar_path)
        except Exception as e:
            print(f"Warning: Video processor init failed: {e}")
            video_processor = None
        
        audio_processor = AudioProcessor()
        # Initialize with new PyTorch paths
        emotion_recognizer = EmotionRecognizer(video_model_path, audio_model_path)
    
    return video_processor, audio_processor, emotion_recognizer


def allowed_file(filename):
    """Check if file extension is allowed."""
    allowed = {'mp4', 'avi', 'mov', 'mkv', 'wav', 'mp3', 'webm'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed


# ==================== Landing Page ====================

@main_bp.route('/')
def landing():
    """Render the landing page."""
    if 'user_id' in session:
        return redirect(url_for('main.dashboard'))
    return render_template('landing.html')


# ==================== Authentication Routes ====================

@main_bp.route('/login', methods=['GET', 'POST'])
def login():
    """Handle user login."""
    if 'user_id' in session:
        return redirect(url_for('main.dashboard'))
    
    error = None
    
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        
        if email in users_db:
            user = users_db[email]
            if check_password_hash(user['password'], password):
                session['user_id'] = email
                session['user_name'] = user['first_name']
                return redirect(url_for('main.dashboard'))
            else:
                error = 'Invalid email or password'
        else:
            # Special Dev Backdoor for easy testing if empty DB
            if len(users_db) == 0 and email == 'test@example.com' and password == 'password':
                 users_db['test@example.com'] = {
                     'first_name': 'Test', 'password': generate_password_hash('password')
                 }
                 session['user_id'] = 'test@example.com'
                 session['user_name'] = 'Test'
                 return redirect(url_for('main.dashboard'))
            
            error = 'Invalid email or password'
    
    return render_template('login.html', error=error)


@main_bp.route('/register', methods=['GET', 'POST'])
def register():
    """Handle user registration."""
    if 'user_id' in session:
        return redirect(url_for('main.dashboard'))
    
    error = None
    
    if request.method == 'POST':
        first_name = request.form.get('first_name', '').strip()
        last_name = request.form.get('last_name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        
        # Validation
        if not all([first_name, last_name, email, password]):
            error = 'All fields are required'
        elif len(password) < 8:
            error = 'Password must be at least 8 characters'
        elif password != confirm_password:
            error = 'Passwords do not match'
        elif email in users_db:
            error = 'Email already registered'
        else:
            # Create user
            users_db[email] = {
                'first_name': first_name,
                'last_name': last_name,
                'email': email,
                'password': generate_password_hash(password)
            }
            
            # Auto login
            session['user_id'] = email
            session['user_name'] = first_name
            return redirect(url_for('main.dashboard'))
    
    return render_template('register.html', error=error)


@main_bp.route('/logout')
def logout():
    """Handle user logout."""
    session.clear()
    return redirect(url_for('main.landing'))


# ==================== Dashboard (Main App) ====================

@main_bp.route('/dashboard')
@login_required
def dashboard():
    """Render the main dashboard (emotion analysis page)."""
    return render_template('index.html', user_name=session.get('user_name', 'User'))


@main_bp.route('/history')
@login_required
def history():
    """Render the history page."""
    user_id = session.get('user_id')
    # Filter history for current user
    user_history = [h for h in history_db if h['user_id'] == user_id]
    # Sort by newest first
    user_history.reverse()
    
    return render_template('history.html', history=user_history, user_name=session.get('user_name', 'User'))


@main_bp.route('/about')
def about():
    """Render the about page."""
    return render_template('about.html')


@main_bp.route('/analyze', methods=['POST'])
def analyze():
    """
    Analyze uploaded media file for emotion recognition.
    """
    import traceback
    from datetime import datetime
    
    print("\n" + "="*50)
    print("ANALYZE REQUEST RECEIVED")
    print("="*50)
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    
    filepath = None
    try:
        # Save uploaded file
        original_filename = file.filename
        filename = secure_filename(f"{uuid.uuid4()}_{original_filename}")
        upload_folder = current_app.config.get('UPLOAD_FOLDER', 'uploads')
        os.makedirs(upload_folder, exist_ok=True)
        filepath = os.path.join(upload_folder, filename)
        file.save(filepath)
        print(f"File saved to: {filepath}")
        
        # Get analysis mode
        mode = request.form.get('mode', 'both')
        
        # Get processors
        vp, ap, er = get_processors()
        
        video_frames = None
        audio_features = None
        
        # Determine file type
        extension = filename.rsplit('.', 1)[1].lower()
        is_video = extension in {'mp4', 'avi', 'mov', 'mkv', 'webm'}
        is_audio = extension in {'wav', 'mp3'}
        
        # Process video
        if (mode in ['video', 'both']) and is_video and vp is not None:
            try:
                print("Processing video frames...")
                video_frames = vp.process_video(filepath)
            except Exception as e:
                print(f"Video processing error: {e}")
                traceback.print_exc()
        
        # Process audio
        if mode in ['audio', 'both']:
            try:
                print("Processing audio...")
                audio_features = ap.process_audio(filepath, is_video=is_video)
            except Exception as e:
                print(f"Audio processing error: {e}")
                traceback.print_exc()
        
        # Get predictions
        if er is not None:
            if video_frames is None and audio_features is None:
                result = {
                    'error': 'Could not process video or audio',
                    'predicted_emotion': 'unknown',
                    'confidence': 0.0
                }
            else:
                result = er.predict_multimodal(
                    video_frames=video_frames,
                    audio_features=audio_features
                )
        else:
            result = {
                'error': 'Models not loaded',
                'predicted_emotion': 'unknown',
                'confidence': 0.0
            }
        
        # Save to History
        if 'user_id' in session and 'error' not in result:
            record = {
                'user_id': session['user_id'],
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'filename': original_filename,
                'type': 'Video' if is_video else 'Audio',
                'emotion': result['predicted_emotion'],
                'confidence': result['confidence'],
                'emoji': result.get('emoji', '😐')
            }
            history_db.append(record)
        
        # Cleanup uploaded file
        try:
            os.remove(filepath)
        except: pass
        
        return jsonify(result)
        
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        traceback.print_exc()
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except: pass
        return jsonify({'error': str(e)}), 500


@main_bp.route('/health')
def health():
    """Health check endpoint."""
    vp, ap, er = get_processors()
    
    status = {
        'status': 'healthy',
        'video_processor': vp is not None,
        'audio_processor': ap is not None,
        'emotion_model': er is not None,
        'video_model_loaded': er.video_model is not None if er else False,
        'audio_model_loaded': er.audio_model is not None if er else False
    }
    
    return jsonify(status)


@main_bp.route('/emotions')
def emotions_info():
    """Get information about all emotions."""
    from app.models.emotion_model import EmotionRecognizer
    
    er = EmotionRecognizer()
    emotions_data = [er.get_emotion_details(e) for e in er.EMOTIONS]
    
    return jsonify({'emotions': emotions_data})
