Title: AI-Powered Diagnosis of Pneumonia Using Deep Learning

Project Description:
This project trains a Convolutional Neural Network (CNN) using TensorFlow/Keras to classify chest X-ray images as Normal or Pneumonia. Images are loaded from folder-based datasets, resized to 224×224, normalized (rescale=1./255), and fed into a compact CNN. The model is trained for 15 epochs and saved as an .h5 file for later inference or fine-tuning.

Technology Used:
Python 3.8+
TensorFlow / Keras
NumPy

Dataset Structure:
Place images in class-named subfolders for training and validation:

Datasets/
Train/
NORMAL/
PNEUMONIA/
Val/
NORMAL/
PNEUMONIA/

How to Run:

1)Install dependencies:
2)pip install tensorflow numpy
3)Prepare data:
4)Organize your dataset as shown above.
Update the Train and Val folder paths in the script.
Train:
5)n your training script (e.g., cnn_main_program.py).
The model will train for 15 epochs and save to model.h5 (ensure the output directory exists).

6)Inference:
For folder testing: run TestCode_For_Folder.py after setting the model path, input folder, and output CSV path.

For single image testing: run TestCode_For_SingleImage.py after setting the model path, image path, and output CSV path.

7)Output:

Predictions are saved as a CSV file at your specified location.