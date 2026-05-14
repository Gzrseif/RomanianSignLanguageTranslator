import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Based on the research paper [cite: 55]
CATEGORIES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
              'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']
IMG_SIZE = 128 
NUM_CLASSES = 26 

# DATA LOADING FUNCTION
def load_data(directory):
    X = []
    y = []
    for category in CATEGORIES:
        path = os.path.join(directory, category)
        if not os.path.exists(path):
            continue
        class_num = CATEGORIES.index(category)
        
        for img in os.listdir(path):
            try:
                img_path = os.path.join(path, img)
                img_array = cv2.imread(img_path)
                img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                resized_img = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
                X.append(resized_img)
                y.append(class_num)
            except Exception:
                pass
    return np.array(X), np.array(y)

# Loading the data 
print("Loading data... please hang tight! ")
X_train, y_train = load_data('train')
X_val, y_val = load_data('validation')
X_test, y_test = load_data('test')

# PREPROCESSING (NUMPY & KERAS)

# Normalize pixels to [0, 1]

X_train = X_train.astype('float32') / 255.0
X_val = X_val.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# One hot encode the labels 

y_train_cat = to_categorical(y_train, NUM_CLASSES)
y_val_cat = to_categorical(y_val, NUM_CLASSES)
y_test_cat = to_categorical(y_test, NUM_CLASSES)

print("Preprocessing complete.")

# CNN Arch


model = models.Sequential([
    # Layer 1
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    layers.MaxPooling2D((2, 2)),
    
    # Layer 2
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Layer 3
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Layer 4
    layers.Conv2D(256, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5), # Regularization to prevent overfitting 
    layers.Dense(NUM_CLASSES, activation='softmax') # Output layer 
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()


# MODEL TRAINING

datagen = ImageDataGenerator(
    rotation_range=5,      # 0.05 rotation factor
    zoom_range=0.2,        # 0.2 zoom factor
    horizontal_flip=True   # Horizontal flip
)

print("\nStarting the training process...")
print("Note: This may take a while depending on your hardware.")

# Training for 20 epochs to establish a baseline
# The paper suggests that augmentation and dropout (0.5) significantly
# improve model robustness

history = model.fit(
    datagen.flow(X_train, y_train_cat, batch_size=32),
    validation_data=(X_val, y_val_cat),
    epochs=20,
    verbose=1
)

model.save('rsl_model.keras')
print("Model saved to disk!")

# EVALUATION & VISUALIZATION (THE FUN PaRT!!)
def plot_learning_curves(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(14, 6))

    # Plotting Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, 'bo-', label='Training Accuracy')
    plt.plot(epochs_range, val_acc, 'ro-', label='Validation Accuracy')
    plt.title('Training vs. Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plotting Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, 'bo-', label='Training Loss')
    plt.plot(epochs_range, val_loss, 'ro-', label='Validation Loss')
    plt.title('Training vs. Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

# Execute the visualization
plot_learning_curves(history)

# Load the trained model from memory to not have to do 20 epochs each time to test something 


cap = cv2.VideoCapture(0)

print("Starting real-time test. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Preprocessing: Mirror, Resize, and Normalize
    # We mirror the frame so it acts like a mirror for you
    
    frame = cv2.flip(frame, 1)
    
    # Create a square crop of the center for the hand
    
    height, width, _ = frame.shape
    size = min(height, width)
    start_x = (width - size) // 2
    start_y = (height - size) // 2
    roi = frame[start_y:start_y+size, start_x:start_x+size]
    
    # Resize to 128x128 as per specs
    
    img_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (128, 128))
    img_normalized = img_resized.astype('float32') / 255.0
    img_final = np.expand_dims(img_normalized, axis=0)

    #  Prediction
    prediction = model.predict(img_final, verbose=0)
    best_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    predicted_letter = CATEGORIES[best_index]

    # Display Results
    # Draw a box where the hand should be
    
    cv2.rectangle(frame, (start_x, start_y), (start_x+size, start_y+size), (0, 255, 0), 2)
    
    # Write the letter and confidence score
    text = f"{predicted_letter} ({confidence:.1f}%)"
    cv2.putText(frame, text, (start_x, start_y - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('LSR Real-Time Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# # # # 

cap = cv2.VideoCapture(0)

print("Starting real-time test. Hold your hand in the green box.")
print("Press 'q' to stop.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Preprocessing: Mirror and Crop
    frame = cv2.flip(frame, 1) # Mirror effect for easier signing
    
    height, width, _ = frame.shape
    size = min(height, width)
    start_x = (width - size) // 2
    start_y = (height - size) // 2
    roi = frame[start_y:start_y+size, start_x:start_x+size]
    
    # m,atch the model's training format (128x128 RGB normalized)
    img_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (128, 128))
    img_normalized = img_resized.astype('float32') / 255.0
    img_final = np.expand_dims(img_normalized, axis=0)

    # Prediction
    prediction = model.predict(img_final, verbose=0)
    best_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    predicted_letter = CATEGORIES[best_index]

    # Visual Feedback
    cv2.rectangle(frame, (start_x, start_y), (start_x+size, start_y+size), (0, 255, 0), 2)
    display_text = f"Letter: {predicted_letter} ({confidence:.1f}%)"
    cv2.putText(frame, display_text, (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('LSR Real-Time Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# THIS IS TO TEST AND FIND OUT WHICH LETTERS The AI makes mistakes at (M AND M WERE PRESENT!)
# Get predictions for the test set 
# I imported the libraries again because i wanted to test this cell specifically.

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

import numpy as np
print("Generating predictions for the confusion matrix...")
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1) # Convert probabilities to class indices
y_true = np.argmax(y_test_cat, axis=1)     # Convert one-hot labels back to indices

# Compute the matrix
cm = confusion_matrix(y_true, y_pred_classes)

# Plot the matrix using Seaborn
plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=CATEGORIES, 
            yticklabels=CATEGORIES)

plt.title('Confusion Matrix: Romanian Sign Language Alphabet')
plt.ylabel('Actual Letter')
plt.xlabel('AI Prediction')
plt.show()