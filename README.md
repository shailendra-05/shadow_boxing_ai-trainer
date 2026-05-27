# Shadow Boxing AI Trainer 

An AI-powered shadow boxing analysis system built using OpenCV, MediaPipe, PyTorch, and Streamlit.

The project analyzes boxing movements from webcam/video input and provides real-time feedback on:

- Guard position
- Hip engagement
- Arm overextension
- Punch classification
- Punch correction feedback

---

## Features

Real-time pose detection using MediaPipe  
Joint angle calculation using NumPy  
Punch classification using PyTorch Neural Network  
Feedback system for boxing technique correction  
Streamlit web interface for execution  
Dataset generation pipeline from boxing videos  

---

## Technologies Used

- Python
- OpenCV
- MediaPipe
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Streamlit

---

## Project Structure

```bash
shadow_boxing_ai_trainer/
│
├── app.py                  # Streamlit execution app
├── shadow_boxing.py        # Training + dataset pipeline
├── requirements.txt
├── README.md
│
├── models/
│   └── shadow_model.pth
│
└── dataset/
    └── shadow_boxing_data2.csv