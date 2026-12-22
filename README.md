
# Table of Contents

- [Introduction](#introduction)
- [How to Run](#howtorun)
- [Privacy](#privacy)
- [Results](#results)
- [Further Work](#work)

---

<a name="introduction"/>

# Introduction

This repository contains a **real-time violence detection system** that works with any standard webcam.  

The solution is built on top of **CLIP (Contrastive Language–Image Pretraining)** from OpenAI, which encodes both images and text into the same vector space. This makes it possible to analyze video frames and compare them against predefined labels in the `settings.yaml` file to classify each frame in real time.  

The pipeline runs **fully offline**, without relying on any cloud services, ensuring low latency and efficient resource usage — ideal for controlled environments or proof-of-concept systems that need real-time video inference.  

You can customize the **labels for detection** by editing the `labels` field in the `settings.yaml` file. Adding new labels with descriptive text allows the model to generalize to additional scenarios effectively.

---

<a name="howtorun"/>

# How to Run

### 1. Requirements
- **Operating System:** Windows, Linux, or macOS  
- **Python:** **Python 3.9** is recommended for best compatibility  
- **Dependencies:** Listed in `requirements.txt`

---

### 2. Install dependencies
In your terminal, run:
```bash
pip install -r requirements.txt
```

---

### 3. Run real-time detection
To start the detection pipeline using your webcam:
```bash
python webcam.py
```

Optional arguments:
- `--camera`: Camera index (default is `0` if you have only one camera).  
- `--record`: Save **anonymised** video to `./recordings`. See [Privacy](#privacy).
```bash
python webcam.py --record
```

Which labels raise an alert is set by `alert-labels` in `settings.yaml`. The old `--binary-settings` flag is still accepted but no longer needed.

If the lens is covered or there is no image, the screen shows **NOT MONITORING** instead of a prediction.

### Tests
```bash
python -m unittest discover tests
```

---

### 4. Use the model in your own code
You can also import the model into your Python scripts for static image processing:

```python
from model import Model
import cv2

model = Model()
image = cv2.imread('./your_image.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

result = model.predict(image=image)
print('Prediction:', result['label'], '| Confidence:', result['confidence'])
```

---

<a name="privacy"/>

# Privacy

- Nothing is saved unless you use `--record`. The live window shows the original image.
- Recordings have the **whole frame** pixelated, not only detected faces, because a missed face would be stored in clear. The original frame is never written to disk.
- Recordings older than `retention-days` (default: 7) are deleted when the program starts and every hour while it runs. If the program is not running, nothing is deleted.
- Files are not encrypted, and pixelation reduces but does not eliminate the chance of recognising someone (clothing, place, movement). Treat recordings as personal data under the LGPD.
- An alert means "possible violence, check". It should not trigger automatic action against anyone.

---

<a name="results"/>

# Results

Here is an example of the system running in **real time** using a **Logitech C922 webcam**, operating at **1280x720 and 15 FPS**.

![Example GIF](./results/example.gif)

The image was pixelated for privacy. Test images and videos are not included in this repository; keep yours in `data/`, which is ignored by Git.

The system includes **temporal smoothing**, which checks multiple frames (default: 12) before triggering an alert, reducing false positives in live scenarios.

---

<a name="work"/>

# Further Work

Planned improvements for future iterations:
- Export the model to **ONNX** for reduced latency and better inference performance;  
- Integration with automated alert systems;  
- Dynamic threshold tuning for different environments;  
- Support for multi-camera input;  
- Web-based monitoring interface for real-time alerts.

---