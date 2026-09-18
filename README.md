# AutoVision - AI Based Number Plate Detection System

An AI-powered web application for automatic vehicle number plate detection and recognition using computer vision and optical character recognition (OCR).

The system detects the license plate from an uploaded image or camera capture and extracts the vehicle registration number using a custom-trained YOLOv5 model and EasyOCR.

---

## Features

- Upload vehicle images for number plate detection.
- Capture images directly using the device camera.
- Automatic license plate localization using YOLOv5.
- Text extraction from detected plates using EasyOCR.
- Displays detected plate number along with confidence score.
- Light and Dark theme support.

---

## Technologies Used

### Backend
- Python
- Flask
- PyTorch
- OpenCV
- EasyOCR

### Machine Learning
- YOLOv5
- Custom trained license plate detection model

### Frontend
- HTML
- CSS
- JavaScript

---

## Project Structure

```text
Number_plate_system/
│
├── main.py                  # Final application (Detection + OCR)
├── app.py                   # Earlier detection-only implementation
├── models/
│   └── best.pt              # Trained YOLOv5 model weights
│
├── templates/
│   └── index.html
│
├── static/
│   ├── styles.css
│   └── script.js
│
├── uploads/                 # Stores uploaded images temporarily
│
├── yolov5/                  # YOLOv5 dependency (not included in repository)
│
├── requirements.txt
└── README.md
```

---

## Running the Project

The final version of the application is contained in:

```text
main.py
```

Run the application using:

```bash
python main.py
```

Then open:

```text
http://127.0.0.1:5000
```

in your browser.

---

## Additional Setup

This project depends on the YOLOv5 repository.

Clone YOLOv5 into the project root directory before running:

```bash
git clone https://github.com/ultralytics/yolov5.git
```

---

## Environment Information

This project was originally developed and tested using:

- Python 3.10
- PyTorch 2.x
- Flask
- EasyOCR

Running the project on newer Python versions (such as Python 3.14+) may require dependency updates.

---

## Academic Project Notice

This repository is preserved as the final submitted version of the college project and is intended for academic and portfolio purposes.

---

## License

This project is intended for educational and non-commercial use.