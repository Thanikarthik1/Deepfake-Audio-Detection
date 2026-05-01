import torch
import torch.nn as nn
import torchvision.models as models
import librosa
import numpy as np
import gradio as gr

# 1. Model Initialization (Must match the architecture used in Colab)
model = models.resnet18()
model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
model.fc = nn.Linear(model.fc.in_features, 2)

# Load your 'brain'
model.load_state_dict(torch.load("deepfake_resnet18_weights.pth", map_location='cpu'))
model.eval()

# 2. Prediction Logic
def predict(audio_path):
    # Process audio same as we did in Colab
    audio, sr = librosa.load(audio_path, sr=16000)
    audio = audio[:64000] if len(audio) > 64000 else np.pad(audio, (0, 64000-len(audio)))
    
    # Extract Mel-spectrogram
    mel = librosa.feature.melspectrogram(y=audio, sr=16000, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # Prepare for PyTorch (Add channel and batch dimensions)
    input_tensor = torch.tensor(mel_db).unsqueeze(0).unsqueeze(0).float()
    
    # Get prediction
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)
        score = probs[0][1].item() # Confidence of "Spoof"
        
    return "Spoof (Deepfake Detected)" if score > 0.5 else "Bonafide (Human Voice)"

# 3. Create Professional Web Interface
demo = gr.Interface(
    fn=predict, 
    inputs=gr.Audio(type="filepath", label="Upload Audio for Analysis"), 
    outputs="text",
    title="Deepfake Audio Detection System",
    description="Upload a .wav or .flac file to detect if it is AI-generated."
)

if __name__ == "__main__":
    demo.launch()