import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model

# So the whole purpose of this file is live testing which means we are going to use the saved training to test current operations such as Confusion Matrix and webcam issues 
# So we don'th have to EPOCH 20 TIMES which takes a lot of GPU AND CPU Power and my laptop only operates with a CPU while this is a GPU heavy task

DATA_PATH = r'C:\Users\seifg\Desktop\nnga project\project1\validation'

CATEGORIES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
              'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']

# 1. Load the trained model
try:
    model = load_model('rsl_model.keras')
    print("Successfully loaded your 90% accuracy model!")
except:
    print("Error: Could not find 'rsl_model.keras'. Make sure the file is in this folder.")

# --- PART A: GENERATE CONFUSION MATRIX ---
def load_and_test_matrix(directory):
    print("Loading test data for Confusion Matrix...")
    X_test, y_true = [], []
    
    for category in CATEGORIES:
        path = os.path.join(directory, category)
        if not os.path.exists(path): continue
        class_num = CATEGORIES.index(category)
        
        # We only need a few images per class to generate a matrix quickly
        for img in os.listdir(path):
            try:
                img_path = os.path.join(path, img)
                img_array = cv2.imread(img_path)
                img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                resized_img = cv2.resize(img_rgb, (128, 128))
                X_test.append(resized_img)
                y_true.append(class_num)
            except: pass
            
    X_test = np.array(X_test).astype('float32') / 255.0
    y_true = np.array(y_true)
    
    print("Generating predictions...")
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Create the Heatmap
    cm = confusion_matrix(y_true, y_pred_classes)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CATEGORIES, yticklabels=CATEGORIES)
    plt.title('Confusion Matrix: RSL Recognition')
    plt.ylabel('Actual Letter')
    plt.xlabel('AI Prediction')
    print("\nClose the chart window to start the Live Webcam test.")
    plt.show()

# Run the matrix  
if os.path.exists(DATA_PATH):
    load_and_test_matrix(DATA_PATH)
else:
    print(f"Skipping Matrix: Folder '{DATA_PATH}' not found.")


# --- LIVE WEBCAM RECOGNITION ---
cap = cv2.VideoCapture(0)
print("\nStarting real-time test. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    
    h, w, _ = frame.shape
    size = 350 
    start_x, start_y = (w - size) // 2, (h - size) // 2
    roi = frame[start_y:start_y+size, start_x:start_x+size]
    
    img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128))
    img = img.astype('float32') / 255.0 
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img, verbose=0)
    letter = CATEGORIES[np.argmax(pred)]
    conf = np.max(pred) * 100

    # UI Overlay
    cv2.rectangle(frame, (start_x, start_y), (start_x+size, start_y+size), (0, 255, 0), 2)
    cv2.rectangle(frame, (start_x, start_y - 40), (start_x + 200, start_y), (0,0,0), -1)
    cv2.putText(frame, f"{letter}: {conf:.1f}%", (start_x + 5, start_y - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow('RSL Live Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()