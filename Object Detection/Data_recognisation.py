import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model_path = 'keras_model.h5'  # Adjust the path if necessary
try:
    model = load_model(model_path)
    print(f"Loaded model from {model_path}")
except FileNotFoundError:
    print(f"Error: Model file '{model_path}' not found. Make sure the path is correct.")
    

# Load class labels
labels_path = 'labels.txt'  # Adjust the path if necessary
try:
    with open(labels_path, 'r') as f:
        class_labels = f.read().splitlines()
    print(f"Loaded class labels from {labels_path}")
except FileNotFoundError:
    print(f"Error: Labels file '{labels_path}' not found. Make sure the path is correct.")

# Function to preprocess input frame
def preprocess_frame(frame):
    # Resize frame to match model expected sizing
    resized_frame = cv2.resize(frame, (244, 244))
    # Normalize pixel values to [0, 1]
    normalized_frame = resized_frame / 255.0
    # Expand dimensions to match model input_shape (batch_size, height, width, channels)
    input_data = np.expand_dims(normalized_frame, axis=0)
    return input_data

# Function to perform object detection
def detect_objects(frame, model, class_labels):
    # Preprocess the frame
    input_data = preprocess_frame(frame)

    # Perform inference
    predictions = model.predict(input_data)
    # Get the predicted class with highest probability
    predicted_class_index = np.argmax(predictions)
    predicted_class_label = class_labels[predicted_class_index]

    return predicted_class_label

# Initialize webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Main loop to capture frames from the webcam
while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Perform object detection on the frame
    try:
        predicted_class = detect_objects(frame, model, class_labels)
    except NameError:
        print("Error: Model or labels not loaded correctly. Exiting.")
        break

    # Display bounding box and label on the frame
    cv2.putText(frame, f'Predicted: {predicted_class}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Object Detection', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close OpenCV windows
cap.release()
cv2.destroyAllWindows()
