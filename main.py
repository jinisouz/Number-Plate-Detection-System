import os
import sys
import pathlib
from pathlib import Path
from flask import Flask, render_template, request, jsonify
import torch
import cv2
import numpy as np
import easyocr

# Add YOLOv5 path so imports work
sys.path.insert(0, str(Path('yolov5').resolve()))
from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes
from utils.augmentations import letterbox

app = Flask(__name__)

# Fix PosixPath error on Windows
if sys.platform == "win32":
    pathlib.PosixPath = pathlib.WindowsPath

# Load YOLOv5 model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_path = 'models/best.pt'   # path to your trained weights
model = DetectMultiBackend(model_path, device=device)
model.eval()

# Load EasyOCR
ocr = easyocr.Reader(['en'])

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Read original image
    img0 = cv2.imread(filepath)
    if img0 is None:
        return jsonify({'error': 'Invalid image'}), 400

    # Preprocess for YOLO
    img = letterbox(img0, 640, stride=32, auto=True)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
    img = np.ascontiguousarray(img)
    img_tensor = torch.from_numpy(img).to(device).float()
    img_tensor /= 255.0
    if img_tensor.ndimension() == 3:
        img_tensor = img_tensor.unsqueeze(0)

    # Run YOLO inference
    pred = model(img_tensor)
    pred = non_max_suppression(pred, 0.25, 0.45, max_det=1)[0]

    plate_text = ""
    confidence = 0.0

    if pred is not None and len(pred):
        pred[:, :4] = scale_boxes(img_tensor.shape[2:], pred[:, :4], img0.shape).round()
        for *xyxy, conf, cls in pred:
            x1, y1, x2, y2 = map(int, xyxy)
            roi = img0[y1:y2, x1:x2]

            # Run OCR on cropped ROI
            if roi.size > 0:
                ocr_result = ocr.readtext(roi)
                if ocr_result and len(ocr_result) > 0:
                    plate_text = ocr_result[0][1]  # second element is text
                    confidence = float(conf)

    return jsonify({
        'plate_text': plate_text if plate_text else "No plate detected",
        'confidence': confidence
    })


if __name__ == '__main__':
    app.run(debug=True)
