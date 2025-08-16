# Sign Language Recognition using Deep Learning

This project implements a **Real-Time Sign Language Recognition System** using **MediaPipe, LSTM, and TensorFlow/Keras**.  
It captures hand landmarks via webcam, extracts key features, and classifies gestures into predefined sign language actions.

---

## 🚀 Features
- Real-time hand landmark detection using **MediaPipe**.
- Sequence-based sign recognition with **LSTM deep learning model**.
- Trained model stored as **Sign_lang.h5**.
- Visualization of prediction probabilities.
- Extendable for larger datasets and more gestures.

---

🌍 Overview

Sign language is an essential mode of communication for the hearing-impaired community.
This project leverages Computer Vision and Deep Learning to recognize sign gestures in real-time using a webcam.

The workflow involves:
🔹Capturing keypoints (hand, face, and body landmarks) using MediaPipe Holistic.
🔹Building sequences of 30 frames per sign gesture.
🔹Training an LSTM model to classify sequences into specific signs.
🔹Running real-time inference with webcam feed and predicting gestures.

✨ Features

🔹 Real-time hand & body landmark detection using MediaPipe.
🔹 Sequence-based gesture recognition with LSTM deep learning model.
🔹 Pre-trained model included: Sign_lang.h5.
🔹 Easy-to-extend dataset for additional signs.
🔹 Probability visualization for each detected sign.


📊 Dataset

🔹Input: 30-frame sequences per gesture.
🔹Landmarks extracted: Face, hand, and pose keypoints using MediaPipe (1662 features per frame).
🔹Classes: Custom-defined signs (e.g., Hello, Thanks, Yes, No, I Love You).

Preprocessing:

🔹Normalized landmark coordinates.
🔹Stored sequences as NumPy arrays.
🔹Label encoding using Scikit-Learn.

If you want to add new gestures:
1. Update the actions list in the notebook.
2. Collect new sequences via webcam.
3. Retrain the model.

🧠 Model Architecture

🔹The model is an LSTM-based sequential neural network:
🔹Input shape: (30, 1662) → 30 frames, each with 1662 extracted features.

Layers:

	🔹LSTM(64, return_sequences=True, activation='relu')
	🔹LSTM(128, return_sequences=True, activation='relu')
	🔹LSTM(64, return_sequences=False, activation='relu')
	🔹Dense(64, activation='relu')
	🔹Dense(32, activation='relu')
	🔹Dense(number_of_classes, activation='softmax')
	🔹Loss function: Categorical Crossentropy

🔹Optimizer: Adam
🔹Metrics: Accuracy

The trained model is saved as Sign_lang.h5.
## 📂 Project Structure

├── Sign.ipynb # Jupyter notebook containing code for training & testing
├── Sign_lang.h5 # Pre-trained LSTM model for gesture recognition
├── README.md # Project documentation
├── requirements.txt # Python dependencies



📈 Results
🔹Achieved high accuracy (>90%) for trained gestures.
🔹Real-time detection works smoothly at ~15-20 FPS depending on hardware.
🔹Probability visualization helps interpret predictions.

🔮 Future Improvements

🔹Add support for more signs (expand dataset).
🔹Integrate Text-to-Speech (TTS) for real-time translation.
🔹Develop a web or mobile application for deployment.
🔹Use transformer models for better sequential accuracy.
🔹Improve dataset collection with multiple users for better generalization.

