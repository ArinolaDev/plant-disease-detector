# 🌿 Plant Disease Detector

A real-time plant disease detection app built with **YOLOv8** and deployed with **Streamlit**.
The model was custom trained on 2,320 plant disease images to detect 30 different diseases automatically.

---

## 🚀 Live Demo
👉 [Click here to try the app](https://plant-disease-detector1234.streamlit.app/) 


📱 **Mobile friendly** open on your phone browser and upload 
leaf photos directly from your phone camera for instant 
disease detection in the field.

---

## 🌱 What It Detects

| Plant | Diseases Detected |
|-------|------------------|
| 🍅 Tomato | Early Blight, Late Blight, Mosaic Virus, Yellow Virus, Bacterial Spot, Septoria Spot, Mold, Spider Mites |
| 🌽 Corn | Leaf Blight, Gray Leaf Spot, Rust |
| 🥔 Potato | Early Blight, Late Blight |
| 🍎 Apple | Scab, Rust |
| 🍇 Grape | Black Rot |
| 🫑 Bell Pepper | Leaf Spot |
| 🫐 Blueberry | Healthy detection |
| 🍓 Strawberry | Healthy detection |

---

## 🧠 How It Works

### 1. Custom Training
- Started with **YOLOv8 Nano** pretrained weights
- Applied **Transfer Learning** on 2,320 plant disease images
- Trained for **30 epochs on CPU**
- 30 disease classes learned automatically

### 2. Detection Pipeline
Leaf Image → YOLOv8 Model → Bounding Boxes → Disease Name + Confidence
↓
Treatment Advice Displayed

### 3. Streamlit App Features
- Upload any leaf photo for instant disease detection
- Adjustable confidence threshold slider
- Adjustable max detections slider
- Treatment advice for each detected disease
- Live webcam mode for real time detection
- Side by side original vs detected image

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Training Images | 2,320 |
| Classes | 30 diseases |
| Epochs | 30 on CPU |
| Best Confidence | 0.25 - 0.50 range |

### Training Curves
![Training Results](runs/detect/plant_disease/results.png)

---

## ⚙️ Run It Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Project Structure
plant-disease-detector/
app.py                  ← Streamlit web app
train_plant.py          ← YOLOv8 training script
requirements.txt        ← Dependencies
runs/
detect/
plant_disease/
weights/
best.pt ← Custom trained model
results.png ← Training curves

---

## 💡 What I Learned

The hardest part was understanding why the confidence scores were lower than my previous project. I realised it was because 30 classes need more training data and epochs to learn properly. I was surprised how much the confidence threshold affected results lowering it from 0.5 to 0.25 revealed detections that were actually correct. Next time I would train on Kaggle GPU for 100 epochs and use a larger dataset to push confidence above 0.7.

---

## 🚀 Next Improvements

- Train 100+ epochs on Kaggle GPU for higher confidence
- Add 10,000+ images for better accuracy
- Add severity scoring — mild, moderate, severe
- Add treatment recommendation API
- Build mobile app version for farmers in the field

---

## 🛠️ Built With

- Python 3
- YOLOv8 (Ultralytics)
- Streamlit
- OpenCV
- Roboflow Dataset (2,320 images)

---

*Built as Portfolio Project 3 of 10 demonstrating transfer learning,
multi-class object detection, and agricultural AI applications.*
