📌 Overview

This project uses a webcam feed to detect a hand in real time, track its landmarks, and classify the gesture being shown based on the number of extended fingers. It recognizes six classes:

Gesture	Description
✊ Fist	No fingers extended
☝️ 1	Index finger extended
✌️ 2	Index + middle fingers extended
🤟 3	Index + middle + ring fingers extended
🖖 4	All fingers except thumb extended

🧠 How It Works
Hand Detection & Landmark Extraction — MediaPipe Hands detects the hand in each frame and extracts 21 3D landmarks.
Feature Processing — Landmark coordinates are normalized and the finger states (up/down) are computed based on relative joint positions.
Gesture Classification — Finger states are mapped to one of the six gesture classes using a rule-based method (or a trained ML model, if included).
Display — The predicted gesture label is overlaid on the live video feed.
📁 Project Structure
hand-gesture-recognizer/
├── assets/                 # Demo images/GIFs
├── models/                 # Trained model files (if applicable)
├── src/
│   ├── hand_detector.py    # Hand detection & landmark extraction
│   ├── gesture_classifier.py  # Gesture classification logic
│   └── utils.py            # Helper functions
├── main.py                 # Entry point — runs webcam gesture recognition
├── requirements.txt         # Python dependencies
└── README.md
⚙️ Installation
Clone the repository
bash
   git clone https://github.com/your-username/hand-gesture-recognizer.git
   cd hand-gesture-recognizer
Create a virtual environment (recommended)
bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
Install dependencies
bash
   pip install -r requirements.txt
Requirements
opencv-python
mediapipe
numpy
🚀 Usage

Run the main script to start real-time gesture recognition using your webcam:

bash
python main.py
Press q to quit the application.
Make sure your hand is clearly visible and well-lit in the camera frame.
Optional Arguments
bash
python main.py --camera 0        # Select camera index
python main.py --confidence 0.7  # Set detection confidence threshold
🧪 Training Your Own Model (Optional)

If you'd like to train a custom classifier instead of using the rule-based approach:

Collect landmark data for each gesture using collect_data.py.
Train a model (e.g., a simple neural network or SVM) using train_model.py.
Save the trained model to the models/ directory.
Update gesture_classifier.py to load and use your trained model.
🛠️ Built With
Python
OpenCV
MediaPipe
NumPy
🤝 Contributing

Contributions are welcome! To contribute:

Fork the repository
Create a new branch (git checkout -b feature/your-feature)
Commit your changes (git commit -m 'Add some feature')
Push to the branch (git push origin feature/your-feature)
Open a Pull Request
📄 License

This project is licensed under the MIT License — see the LICENSE file for details.

🙏 Acknowledgements
Google MediaPipe for the hand landmark detection model.
Inspired by various open-source hand gesture recognition projects.
