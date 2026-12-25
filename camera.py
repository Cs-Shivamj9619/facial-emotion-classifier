import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageOps
import numpy as np

# 1. Architecture
class EmotionBrain(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.decider = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.decider(self.features(x))

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# 2. Load model
device = torch.device('cpu')
emotion_model = EmotionBrain(num_classes=len(EMOTIONS))
emotion_model.load_state_dict(torch.load("emotion_brain.pth", map_location=device))
emotion_model.eval()

# Preprocessing: Grayscale -> Stretch contrast -> 48x48
emotion_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Lambda(lambda img: ImageOps.autocontrast(img, cutoff=2)),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# 3. Webcam Loop
cap = cv2.VideoCapture(0)
print("Position your face directly inside the target box. Press 'q' to stop.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip horizontally for a mirror effect (feels natural)
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Define a clean square face target right in the center
    box_size = int(min(h, w) * 0.58)
    cx, cy = w // 2, int(h * 0.45)
    x1 = cx - box_size // 2
    y1 = cy - box_size // 2
    x2 = x1 + box_size
    y2 = y1 + box_size

    # Crop the face region
    face_roi = frame[y1:y2, x1:x2]
    pil_crop = Image.fromarray(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
    emo_tensor = emotion_transform(pil_crop).unsqueeze(0)

    with torch.no_grad():
        out = emotion_model(emo_tensor)
        prob = torch.softmax(out, dim=1)[0]
        pred_idx = torch.argmax(prob).item()
        label = EMOTIONS[pred_idx]
        conf = prob[pred_idx].item() * 100

    # Choose color: Green for happy, Cyan for neutral/surprise, Orange for others
    if label == "happy":
        box_color = (0, 255, 0)
    elif label in ["neutral", "surprise"]:
        box_color = (255, 200, 0)
    else:
        box_color = (0, 140, 255)

    # Draw target box around face
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
    cv2.putText(frame, f"{label.upper()}: {conf:.1f}%", (x1, y1 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, box_color, 2)

    # Top-3 Probabilities Overlay on top-left of the screen
    top_indices = torch.topk(prob, 3).indices.tolist()
    for rank, idx in enumerate(top_indices):
        emo_txt = f"{EMOTIONS[idx]}: {prob[idx].item()*100:.1f}%"
        cv2.putText(frame, emo_txt, (20, 35 + rank * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

    # Show small processed 48x48 preview
    preview = cv2.resize(cv2.cvtColor(np.array(ImageOps.autocontrast(pil_crop.convert("L"))), cv2.COLOR_GRAY2BGR), (100, 100))
    frame[h - 110:h - 10, w - 110:w - 10] = preview
    cv2.rectangle(frame, (w - 110, h - 110), (w - 10, h - 10), (255, 255, 255), 1)

    cv2.imshow("Facial Emotion Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()