# Face Emotion Recognition

A deep learning system that detects a face in a webcam photo and recognises its emotion as one of **7 classes**: angry, disgust, fear, happy, neutral, sad and surprise.


**Try the webcam demo in Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Epsita25/face-emotion-recognition/blob/main/FER_demo.ipynb)

---

## How it works

```
Webcam photo → Haar Cascade finds the face → crop, 48×48 grayscale → CNN → emotion + confidence
```

1. **Face detection:** OpenCV's Haar Cascade (Viola–Jones) locates each face.
2. **Pre-processing:** the face is cropped, converted to grayscale and resized to 48×48.
3. **Classification:** a CNN trained on FER2013 predicts the probability of each of the 7 emotions.
4. **Output:** a green box around the face with the predicted emotion and confidence.

## Dataset

[FER2013](https://www.kaggle.com/datasets/msambare/fer2013): 35,887 grayscale 48×48 face images (28,709 train / 7,178 test). The classes are imbalanced (happy 7,215 vs disgust 436 training images), so **class weights** were used during training.

## Model

| Layer group | Output size |
|---|---|
| Input (grayscale) | 48×48×1 |
| Conv block 1: 2× Conv(64) + BN, MaxPool, Dropout 0.25 | 24×24×64 |
| Conv block 2: 2× Conv(128) + BN, MaxPool, Dropout 0.25 | 12×12×128 |
| Conv block 3: 2× Conv(256) + BN, MaxPool, Dropout 0.25 | 6×6×256 |
| Flatten → Dense(256) + BN + Dropout 0.5 | 256 |
| Dense(7), softmax | 7 |

- Total parameters: **3,510,215** (~13.4 MB)
- Data augmentation: random flip, rotation, zoom
- Optimiser: Adam (lr 1e-3), loss: sparse categorical cross-entropy
- Callbacks: EarlyStopping (patience 8), ReduceLROnPlateau (factor 0.5)
- Trained on Google Colab (T4 GPU): 49 epochs, best weights from epoch 41

## Results

**Test accuracy: 62.09%** on 7,178 unseen images (published FER2013 results are typically 65–73%).

| Emotion | Precision | Recall | F1-score |
|---|---|---|---|
| angry | 0.500 | 0.591 | 0.542 |
| disgust | 0.493 | 0.595 | 0.539 |
| fear | 0.474 | 0.372 | 0.417 |
| happy | 0.893 | 0.793 | **0.840** |
| neutral | 0.554 | 0.637 | 0.593 |
| sad | 0.494 | 0.480 | 0.487 |
| surprise | 0.723 | 0.785 | 0.752 |

![Training curves](training_curves.png)
![Confusion matrix](confusion_matrix.png)

## Files

| File | What it is |
|---|---|
| `FER.ipynb` | Full training notebook (Steps 1–9) |
| `FER_demo.ipynb` | Quick demo: loads the trained model and runs the webcam |
| `emotion_model.keras` | Trained model |
| `class_names.json` | Emotion label order |
| `requirements.txt` | Python libraries |

## Run it yourself

**Easiest:** click the *Open in Colab* badge above, then **Runtime → Run all**, allow the camera and press **Capture**.

**On your own computer:**
```bash
git clone https://github.com/Epsita25/face-emotion-recognition.git
cd face-emotion-recognition
pip install -r requirements.txt
```

## Limitations

- Works best with a frontal, well-lit face.
- Fear and sad are often confused with each other (small 48×48 images).
- The Haar Cascade can occasionally mark face-like patterns as faces.

## Future scope

Transfer learning (VGG / ResNet / EfficientNet), larger datasets (FER+, AffectNet), combining face with voice, and emotion tracking across video frames.

## Team

- **Epsita Dutta**
- **Arijit Majumder**

Government College of Engineering and Ceramic Technology. Industrial training project at **Ardent Computech Pvt. Ltd.** under the guidance of **SK Anarul** (June–August 2026).
