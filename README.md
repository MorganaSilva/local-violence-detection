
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
To start the detection pipeline using your webcam (train the model first, see [step 5](#5-train-the-movement-classifier-experimental)):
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

### 4. Measure the detection
`evaluate.py` runs the same alert rules as the webcam on folders of video clips:
```bash
python evaluate.py --violent data/my-clips/violent --normal data/my-clips/non-violent --csv results.csv
```

It shows how many violent clips were detected, how many normal clips raised an alert, and the time to the first alert. Clips are split by scene: use `--split dev` (default) while adjusting the model and `--split test` only for the final result.

---

### 5. Train the movement classifier (experimental)
A single frame can't tell a fight from a hug, so this uses how the scene **changes** over time. This is what `webcam.py` uses by default (`detector: 'movement'` in `settings.yaml`).

The trained file is not in the repository. Train it with the steps below, or set `detector: 'labels'` to use the first version.

Download [Bus Violence](https://zenodo.org/records/7044203) (Ciampi et al., 2022, non-commercial use, recorded with actors), extract it to `data/bus-violence/clips` and run:
```bash
python extract_features.py data/bus-violence/clips data/bus-violence/features.npz
python train.py data/bus-violence/features.npz --save data/bus-violence/movement.npz
```

Results on 1,400 clips, each camera tested by a model that never saw it:

| | AUC (0.5 = chance) | Violent clips detected |
|---|---|---|
| Current CLIP labels | 0.54 (official test split) | 0 of 140 |
| Movement classifier | 0.76 to 0.86 | 8% to 52%, with 5% false alerts |

It still gives **many false alerts**: in a 59 s video of a fire, with people running and no fight, it alerted 2 to 6 times, depending on which frames were analysed. The score is shown on the screen, and `movement-threshold` changes how sensitive it is.

---

### 6. Use the model in your own code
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

- The camera is only used while `webcam.py` is running. It turns off when you press `q`, close the window or press `Ctrl+C`, and by itself after `max-minutes` (default: 30, `0` = no limit).
- The live window is pixelated too. Use `--show-original` to see the real image.
- Nothing is sent over the internet, and nothing is saved unless you use `--record`.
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
