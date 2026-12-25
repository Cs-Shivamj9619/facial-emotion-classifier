# Real-Time Facial Emotion Classifier

A PyTorch Convolutional Neural Network (`EmotionBrain`) trained on the FER-2013 dataset to classify 7 facial expressions in real time via webcam.

## Supported Emotions
`angry` | `disgust` | `fear` | `happy` | `neutral` | `sad` | `surprise`

## Files
- `train.ipynb` — Google Colab notebook that trains the 3-block CNN on FER-2013 (`msambare/fer2013`) for 15 epochs (63.44% training accuracy) and saves `emotion_brain.pth`.
- `camera.py` — OpenCV webcam script that crops the centered face box, runs 48x48 grayscale autocontrast preprocessing, and displays the predicted emotion and top-3 probabilities.
- `emotion_brain.pth` — Trained PyTorch model weights.
- `requirements.txt` — Required Python packages.

## How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/Cs-Shivamj9619/facial-emotion-classifier.git](https://github.com/Cs-Shivamj9619/facial-emotion-classifier.git)
   cd facial-emotion-classifier