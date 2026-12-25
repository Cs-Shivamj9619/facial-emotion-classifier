# Real-Time Facial Emotion Classifier

A PyTorch Convolutional Neural Network (`EmotionBrain`) trained on the [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) dataset to classify 7 facial expressions in real time via webcam.

## Supported Emotions
`angry` | `disgust` | `fear` | `happy` | `neutral` | `sad` | `surprise`

## Repository Structure
- `camera.py` — OpenCV webcam script that detects and crops the centered face, applies 48×48 grayscale autocontrast preprocessing, and displays the predicted emotion with top-3 probabilities.
- `train.py` — Training script for the 3-block CNN on FER-2013 (`msambare/fer2013`, downloaded via `kagglehub`) for 15 epochs, saving weights to `emotion_brain.pth`.
- `emotion_brain.pth` — Trained PyTorch model weights (2.62 MB).
- `haarcascade_frontalface_default.xml` — OpenCV Haar Cascade classifier for frontal face detection.
- `requirements.txt` — Python dependencies.

## Model Performance
- **Dataset:** FER-2013 (`msambare/fer2013`)
- **Epochs:** 15
- **Training Accuracy:** 63.44%
- **Validation / Test Accuracy:** *(Add your test-set accuracy and confusion matrix here)*

## How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/Cs-Shivamj9619/facial-emotion-classifier.git](https://github.com/Cs-Shivamj9619/facial-emotion-classifier.git)
   cd facial-emotion-classifier
