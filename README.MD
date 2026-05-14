# Romanian Sign Language (RSL) Real-Time Recognition

This project implements a Deep Learning system capable of recognizing static gestures from the Romanian Sign Language (RSL) alphabet. Based on research from Babeș-Bolyai University, the system utilizes a Convolutional Neural Network (CNN) to classify 24 static hand shapes in real-time via a webcam interface.

## 📌 Project Overview
The core of the project is a custom-built CNN architecture trained on a dataset of approximately 26,000 images. The model focuses on the static letters of the RSL alphabet, excluding dynamic signs (Î, J, Ș, Ț, and Z).

### Key Features
* **High Accuracy:** Achieved ~90% validation accuracy, surpassing the 85.7% baseline cited in initial research.
* **Real-Time Inference:** Low-latency recognition using OpenCV with an integrated Region of Interest (ROI) for targeted gesture capture.
* **Performance Diagnostics:** Integrated Confusion Matrix visualization to identify and document inter-class morphological similarities.

## 🛠 Technology Stack
* **Language:** Python 3.x
* **Deep Learning:** TensorFlow / Keras
* **Computer Vision:** OpenCV
* **Analysis & Visualization:** Matplotlib, Seaborn, Scikit-learn
* **Environment:** Anaconda / Spyder

## 🧠 Model Architecture
The model utilizes a 4-layer Sequential CNN designed for hierarchical feature extraction:
1.  **Input Layer:** 128x128 RGB images.
2.  **Convolutional Blocks:** Four layers of 2D Convolution followed by Max Pooling to capture edges and complex textures.
3.  **Regularization:** Dropout (0.5) applied to prevent overfitting by forcing redundant feature representation.
4.  **Output Layer:** Softmax activation producing a probability distribution across 24 categories.

### Data Preprocessing
* **Normalization:** Pixel values are scaled to [0, 1] via $x/255.0$.
* **Augmentation:** Real-time transformations including rotation, zoom, and horizontal flips were used to increase model robustness against varied lighting and backgrounds.

## 📊 Results and Analysis
The model demonstrated strong convergence over 20 epochs.

### Confusion Matrix Insights
While overall performance was high, the Confusion Matrix revealed specific "minimal pair" challenges where the AI struggles with fine-grained differentiation:
* **G vs. H:** Frequent confusion due to the similarity between one and two-finger extensions.
* **H vs. I:** High error rates indicating a need for higher resolution feature extraction for vertical finger placement.
* **M vs. N:** Surprisingly robust performance compared to existing literature, suggesting successful capture of thumb-positioning features.

## 🚀 How to Run
1.  **Environment Setup:**
    ```bash
    conda create -n rsl_project python=3.9
    conda activate rsl_project
    pip install tensorflow opencv-python matplotlib seaborn scikit-learn
    ```
2.  **Training:** Run `CNN_Project.py` to train the model and save the weights as `rsl_model.keras`.
3.  **Real-Time Testing:** Run the live testing script. Use the green box displayed on the screen to position your hand.
    * Press **'q'** to exit the live feed.

## 📝 Observations
* **Background Sensitivity:** Performance is optimal against a neutral, solid-colored background.
* **Lighting:** Consistent lighting improves the confidence scores for similar signs like 'V' and 'W'.
* **Spatial Constraints:** The model is highly effective for 'global shape' letters (e.g., E, O, U) but requires precise hand positioning for 'pointer' letters (e.g., D, G).

---
*Developed as part of an investigation into Computer Vision and Neural Networks for assistive communication technologies.*