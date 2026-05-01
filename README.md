Overview
A high-performance deep learning-based solution designed to distinguish between authentic human speech and AI-generated deepfake audio. This project leverages the ResNet18 architecture with transfer learning and is optimized for deployment via a FastAPI/Gradio web interface.

Key Features
Advanced Detection: Utilizes Mel-spectrogram analysis to identify synthetic artifacts in audio signals.

Optimized Architecture: Fine-tuned ResNet18 model achieving 98.95% accuracy on the ASVspoof 2019 dataset.

Real-time Inference: Fully deployed web application allowing for instant audio analysis.

Balanced Robustness: Implemented custom class-weighting to mitigate the impacts of data imbalance and minimize False Positive rates.

Technical Stack
Deep Learning: PyTorch, Torchvision, ResNet18.

Audio Processing: Librosa (Mel-spectrogram transformation).

Backend/Deployment: FastAPI, Gradio, Hugging Face Spaces.

Evaluation Metrics: Precision, Recall, F1-Score, ROC-AUC.

Performance Metrics
The model was evaluated on a comprehensive unseen validation set:

Accuracy: 98.95%

Precision: 99.48%

Recall: 99.35%

F1-Score: 99.41%

### **Model Setup**
This repository contains the inference code, but the trained `deepfake_resnet18_weights.pth` file (45MB) is hosted externally due to size limitations.

1. **Download the model weights:** [https://huggingface.co/spaces/karthik-the-great/deepfake-audio-detector]
2. **Placement:** After downloading, place the file in the **root directory** of this project folder.
3. **Execution:** Once the file is in place, you can run `python app.py` to start the local interface.
