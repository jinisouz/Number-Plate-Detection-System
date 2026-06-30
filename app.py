import os
from pathlib import Path
import torch
from flask import Flask, request, jsonify
import cv2
import numpy as np
import sys
import pathlib

# Add yolov5 repo path to import DetectMultiBackend
sys.path.insert(0, str(Path('yolov5').resolve()))
from models.common import DetectMultiBackend

app = Flask(__name__)


if sys.platform == 'win32':
    # Monkeypatch to avoid PosixPath error on Windows
    pathlib.PosixPath = pathlib.WindowsPath

# Load your YOLOv5 model (update the path to your custom weights)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_path = 'models/best.pt'  # Your trained model path
model = DetectMultiBackend(model_path, device=device)
model.eval()

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Load image
    img = cv2.imread(filepath)
    if img is None:
        return jsonify({'error': 'Invalid image'}), 400

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Run detection
    results = model(img_rgb)

    # Parse detections: [x1, y1, x2, y2, confidence, class]
    detections = results.xyxy[0].cpu().numpy()
    output = []
    for *box, conf, cls in detections:
        x1, y1, x2, y2 = map(int, box)
        output.append({
            'bbox': [x1, y1, x2, y2],
            'confidence': float(conf),
            'class': model.names[int(cls)]
        })

    # Optionally, you can save or return the image with drawn boxes here if your frontend supports it

    return jsonify({'detections': output})

if __name__ == '__main__':
    app.run(debug=True)
