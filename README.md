# 🌿 LeafScan AI — Yellow Spot Detector

An enterprise-grade AI-powered web application for detecting **Cassava Yellow Spot Disease** in leaf images using a Convolutional Neural Network (CNN) with **Grad-CAM** explainability.

---

## 🚀 Features

- 🔬 **AI Diagnosis** — Upload a leaf photo and get instant classification (Healthy / Mild / Severe Yellow Spot)
- 🔥 **Grad-CAM Heatmaps** — Visual explanations showing which leaf regions triggered the prediction
- 📊 **Analytics Dashboard** — History tracking with confidence trends and class distribution charts
- 🔐 **Role-Based Access Control** — Admin and user roles with secure authentication
- 🌙 **Premium Dark UI** — Modern glassmorphism design with smooth animations

---

## 🛠️ Tech Stack

| Layer       | Technology                        |
|-------------|-----------------------------------|
| Backend     | Python, Flask                     |
| AI Model    | TensorFlow / Keras CNN            |
| Explainability | Grad-CAM (grad-cam library)    |
| Frontend    | HTML, CSS, JavaScript, Chart.js   |
| Database    | SQLite                            |
| Image Processing | OpenCV, Pillow              |

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- pip

### 1. Clone the repository
```bash
git clone https://github.com/sanjayvignesh28/yellow_spot_detector.git
cd yellow_spot_detector
```

### 2. Create & activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r yellow_spot_detector/requirements.txt
```

### 4. Add the trained model
Place your trained model file at:
```
yellow_spot_detector/models/best_model.keras
```
> The model is not included in this repo due to file size. Train it using `train.py` or contact the author.

### 5. Initialize the database
```bash
cd yellow_spot_detector
python init_db.py
```

### 6. Run the app
```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## 🏋️ Training the Model

To train from scratch:

```bash
cd yellow_spot_detector
python prepare_dataset.py   # Prepares dataset from raw_data/
python train.py             # Trains the CNN model
```

---

## 📁 Project Structure

```
yellow_spot_detector/
├── app.py                  # Flask application entry point
├── init_db.py              # Database initialization script
├── train.py                # Model training script
├── prepare_dataset.py      # Dataset preparation
├── requirements.txt        # Python dependencies
├── models/
│   └── best_model.keras    # Trained CNN model (not in repo)
├── static/                 # CSS, JS, images
├── templates/              # Jinja2 HTML templates
└── utils/                  # Helper utilities (Grad-CAM, etc.)
```

---

## 📸 Screenshots

> Upload leaf images in JPG or PNG format (max 10MB) for instant AI-powered diagnosis with visual heatmap overlays.

---

## 📄 License

This project is for academic/educational purposes.

---

## 👤 Author

**Sanjay Vignesh** — [sanjayvignesh28](https://github.com/sanjayvignesh28)
