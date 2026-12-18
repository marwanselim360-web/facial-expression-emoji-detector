# Facial Expression & Emoji Detector 😄

## Project Description

This project detects facial expressions from images or camera input and maps the detected expressions to corresponding emojis.

The model recognizes seven facial expressions:

- Angry 😠
- Disgust 🤢
- Fear 😨
- Happy 😄
- Sad 😢
- Surprise 😲
- Neutral 😐

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- Streamlit
- NumPy
- Pillow

## Project Files

- `app.py`: Streamlit application.
- `model.h5`: Trained deep learning model.
- `model.yaml`: Model configuration.
- `facial-emotion-recognition-vgg19-fer2013.ipynb`: Model training notebook.
- `requirements.txt`: Required libraries.

## Trained Model

The trained model file (`model.h5`) can be downloaded from the following link:

[Download model.h5](https://drive.google.com/file/d/1IvRvMkwtrkWjA7m5sUzf-6hM_TI-v9h9/view?usp=drive_link)

Download the file and place it in the project folder before running the application.

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Application

Make sure `model.h5` is in the project folder, then run:

```bash
streamlit run app.py
```

## Dataset

FER2013 Facial Expression Dataset.

## Team Project

Facial Expression & Emoji Detector.
