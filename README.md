# 🧠 Morphological Processing Toolkit

A complete Streamlit web application for binary image analysis using **OpenCV + NumPy only**.

---

## ⚙️ Installation

### 1. Clone / download the files
```
app.py
requirements.txt
README.md
```

### 2. (Recommended) Create a virtual environment
```bash
python -m venv venv

# Activate on macOS/Linux:
source venv/bin/activate

# Activate on Windows:
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Run the App

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## ✨ Features

| Feature | Implementation |
|---|---|
| Image Upload | JPG / PNG, up to 1080p |
| Grayscale conversion | `cv2.cvtColor` |
| Manual thresholding | `cv2.threshold` with slider |
| Otsu's auto-threshold | `cv2.THRESH_OTSU` |
| Dilation | `cv2.dilate` |
| Erosion | `cv2.erode` |
| Opening | `cv2.morphologyEx(MORPH_OPEN)` |
| Closing | `cv2.morphologyEx(MORPH_CLOSE)` |
| Structuring element | `cv2.getStructuringElement` (Rect / Ellipse / Cross) |
| Boundary extraction | Binary − Eroded |
| Connected components | `cv2.connectedComponents` with unique colors |
| Download outputs | PNG download buttons |
| Processing time | Displayed in milliseconds |

---

## 📦 Dependencies (no skimage, no JS)

- `streamlit` — UI framework  
- `opencv-python-headless` — all image processing  
- `numpy` — array manipulation  
- `Pillow` — file decoding helper  
