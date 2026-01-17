/**
 * EmotionAI - Main JavaScript
 * Handles file upload, analysis, and result display
 */

// DOM Elements
const uploadZone = document.getElementById('upload-zone');
const fileInput = document.getElementById('file-input');
const filePreview = document.getElementById('file-preview');
const fileName = document.getElementById('file-name');
const fileSize = document.getElementById('file-size');
const removeFileBtn = document.getElementById('remove-file');
const analyzeBtn = document.getElementById('analyze-btn');
const uploadSection = document.getElementById('upload-section');
const resultsSection = document.getElementById('results-section');
const loadingOverlay = document.getElementById('loading-overlay');
const newAnalysisBtn = document.getElementById('new-analysis-btn');
const modeButtons = document.querySelectorAll('.mode-btn');

// State
let selectedFile = null;
let analysisMode = 'both';

// Emotion configuration
const emotionConfig = {
    angry: { emoji: '😠', color: '#ef4444' },
    calm: { emoji: '😌', color: '#22c55e' },
    disgust: { emoji: '🤢', color: '#a855f7' },
    fearful: { emoji: '😨', color: '#f97316' },
    happy: { emoji: '😊', color: '#eab308' },
    neutral: { emoji: '😐', color: '#3b82f6' },
    sad: { emoji: '😢', color: '#6366f1' }
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
});

function setupEventListeners() {
    // Upload zone events
    if (uploadZone) {
        uploadZone.addEventListener('click', () => fileInput?.click());
        uploadZone.addEventListener('dragover', handleDragOver);
        uploadZone.addEventListener('dragleave', handleDragLeave);
        uploadZone.addEventListener('drop', handleDrop);
    }

    // File input change
    if (fileInput) {
        fileInput.addEventListener('change', handleFileSelect);
    }

    // Remove file button
    if (removeFileBtn) {
        removeFileBtn.addEventListener('click', removeFile);
    }

    // Analyze button
    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', analyzeFile);
    }

    // New analysis button
    if (newAnalysisBtn) {
        newAnalysisBtn.addEventListener('click', resetAnalysis);
    }

    // Mode buttons
    modeButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            modeButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            analysisMode = btn.dataset.mode;
        });
    });
}

// Drag and Drop handlers
function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    uploadZone.classList.add('dragover');
}

function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    uploadZone.classList.remove('dragover');
}

function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    uploadZone.classList.remove('dragover');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFileSelect(e) {
    const files = e.target.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFile(file) {
    // Validate file type
    const allowedTypes = ['video/mp4', 'video/avi', 'video/mov', 'video/mkv', 'video/webm',
                          'audio/wav', 'audio/mp3', 'audio/mpeg'];
    const extension = file.name.split('.').pop().toLowerCase();
    const allowedExtensions = ['mp4', 'avi', 'mov', 'mkv', 'webm', 'wav', 'mp3'];
    
    if (!allowedExtensions.includes(extension)) {
        showError('Please upload a valid video or audio file');
        return;
    }

    selectedFile = file;
    
    // Update UI
    if (fileName) fileName.textContent = file.name;
    if (fileSize) fileSize.textContent = formatFileSize(file.size);
    if (uploadZone) uploadZone.style.display = 'none';
    if (filePreview) filePreview.style.display = 'block';
    if (analyzeBtn) analyzeBtn.disabled = false;
}

function removeFile(e) {
    e?.stopPropagation();
    selectedFile = null;
    if (fileInput) fileInput.value = '';
    if (uploadZone) uploadZone.style.display = 'block';
    if (filePreview) filePreview.style.display = 'none';
    if (analyzeBtn) analyzeBtn.disabled = true;
}

function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

async function analyzeFile() {
    if (!selectedFile) return;

    showLoading(true);

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('mode', analysisMode);

    try {
        const response = await fetch('/analyze', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (result.error) {
            throw new Error(result.error);
        }

        displayResults(result);
    } catch (error) {
        console.error('Analysis error:', error);
        showError(error.message || 'Failed to analyze the file. Please try again.');
        showLoading(false);
    }
}

function displayResults(result) {
    showLoading(false);

    // Hide upload section, show results
    if (uploadSection) uploadSection.style.display = 'none';
    if (resultsSection) resultsSection.style.display = 'block';

    // Main emotion result
    const emotion = result.predicted_emotion || 'unknown';
    const config = emotionConfig[emotion] || { emoji: '😐', color: '#888' };
    
    const resultEmoji = document.getElementById('result-emoji');
    const resultEmotion = document.getElementById('result-emotion');
    
    if (resultEmoji) resultEmoji.textContent = config.emoji;
    if (resultEmotion) {
        resultEmotion.textContent = emotion;
        resultEmotion.style.color = config.color;
    }

    // Confidence ring
    const confidence = result.confidence || 0;
    const confidenceValue = document.getElementById('confidence-value');
    const confidenceRing = document.getElementById('confidence-ring');
    
    if (confidenceValue) {
        confidenceValue.textContent = Math.round(confidence * 100) + '%';
    }
    
    if (confidenceRing) {
        const circumference = 2 * Math.PI * 45;
        const offset = circumference - (confidence * circumference);
        confidenceRing.style.strokeDashoffset = offset;
        confidenceRing.style.stroke = config.color;
    }

    // Probabilities grid
    const probabilitiesGrid = document.getElementById('probabilities-grid');
    if (probabilitiesGrid && result.all_probabilities) {
        probabilitiesGrid.innerHTML = '';
        
        const sortedEmotions = Object.entries(result.all_probabilities)
            .sort((a, b) => b[1] - a[1]);

        sortedEmotions.forEach(([emotionName, prob]) => {
            const eConfig = emotionConfig[emotionName] || { emoji: '😐', color: '#888' };
            const percentage = Math.round(prob * 100);
            
            probabilitiesGrid.innerHTML += `
                <div class="probability-item">
                    <span class="probability-emoji">${eConfig.emoji}</span>
                    <div class="probability-info">
                        <div class="probability-name">${emotionName}</div>
                        <div class="probability-bar">
                            <div class="probability-fill" style="width: ${percentage}%; background: ${eConfig.color};"></div>
                        </div>
                    </div>
                    <span class="probability-value" style="color: ${eConfig.color}">${percentage}%</span>
                </div>
            `;
        });
    }

    // Video result
    const videoResult = document.getElementById('video-result');
    const videoPrediction = document.getElementById('video-prediction');
    if (videoResult && result.video_prediction) {
        videoResult.style.display = 'block';
        const topVideoEmotion = Object.entries(result.video_prediction)
            .sort((a, b) => b[1] - a[1])[0];
        if (videoPrediction && topVideoEmotion) {
            const vConfig = emotionConfig[topVideoEmotion[0]] || { emoji: '😐', color: '#888' };
            videoPrediction.innerHTML = `${vConfig.emoji} ${topVideoEmotion[0]} (${Math.round(topVideoEmotion[1] * 100)}%)`;
        }
    }

    // Audio result
    const audioResult = document.getElementById('audio-result');
    const audioPrediction = document.getElementById('audio-prediction');
    if (audioResult && result.audio_prediction) {
        audioResult.style.display = 'block';
        const topAudioEmotion = Object.entries(result.audio_prediction)
            .sort((a, b) => b[1] - a[1])[0];
        if (audioPrediction && topAudioEmotion) {
            const aConfig = emotionConfig[topAudioEmotion[0]] || { emoji: '😐', color: '#888' };
            audioPrediction.innerHTML = `${aConfig.emoji} ${topAudioEmotion[0]} (${Math.round(topAudioEmotion[1] * 100)}%)`;
        }
    }

    // Scroll to results
    resultsSection?.scrollIntoView({ behavior: 'smooth' });
}

function resetAnalysis() {
    // Reset file selection
    removeFile();
    
    // Show upload section, hide results
    if (uploadSection) uploadSection.style.display = 'block';
    if (resultsSection) resultsSection.style.display = 'none';
    
    // Hide modality results
    const videoResult = document.getElementById('video-result');
    const audioResult = document.getElementById('audio-result');
    if (videoResult) videoResult.style.display = 'none';
    if (audioResult) audioResult.style.display = 'none';
    
    // Scroll to upload
    uploadSection?.scrollIntoView({ behavior: 'smooth' });
}

function showLoading(show) {
    if (loadingOverlay) {
        loadingOverlay.style.display = show ? 'flex' : 'none';
    }
}

function showError(message) {
    alert(message);
}
