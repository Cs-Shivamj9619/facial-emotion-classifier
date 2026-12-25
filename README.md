# Real-Time Facial Emotion Classifier

A PyTorch Convolutional Neural Network (`EmotionBrain`) trained on the FER-2013 dataset to classify 7 facial expressions in real time via webcam.

## Supported Emotions
`angry` | `disgust` | `fear` | `happy` | `neutral` | `sad` | `surprise`

## Repository Structure
- `camera.py` — OpenCV webcam script that detects and crops the centered face, applies 48×48 grayscale autocontrast preprocessing, and displays the predicted emotion with top-3 probabilities.
- `train.py` — Training script for the 3-block CNN on FER-2013 (`msambare/fer2013`, downloaded via `kagglehub`) for 15 epochs, saving weights to `emotion_brain.pth`.
- `emotion_brain.pth` — Trained PyTorch model weights (2.62 MB).
- `haarcascade_frontalface_default.xml` — OpenCV Haar Cascade classifier for frontal face detection.
- `requirements.txt` — Python dependencies.

## Model Details
- **Dataset:** FER-2013 (`msambare/fer2013`)
- **Architecture:** 3-block Convolutional Neural Network (`EmotionBrain`)
- **Training:** 15 epochs (63.44% training accuracy)

## How to Run

1. Clone the repository:

        git clone https://github.com/Cs-Shivamj9619/facial-emotion-classifier.git
        cd facial-emotion-classifier

2. Install dependencies:

        pip install -r requirements.txt

3. Run real-time webcam detection:

        python camera.py

## Retraining the Model (Optional)

With Kaggle access configured, run:

        python train.py

## Tech Stack
Python • PyTorch • torchvision • OpenCV • Pillow • NumPy • kagglehub
