import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import pandas as pd
import os

# Load the saved model
model = tf.keras.models.load_model('D:\\Final Year Project\\Trained model\\model.h5')

#  prediction
def predict_pneumonia(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    prediction = model.predict(img_array)
    return "Pneumonia" if prediction[0][0] > 0.3 else "Normal"

# input
patient_name = input("Enter patient name: ")
xray_path = input("Enter path to patient X-ray image: ")

# Get prediction result
result = predict_pneumonia(xray_path)

# Prepare output in desired format
output_file = 'D:\\Final Year Project\\Output\\test_results.csv'
output_cols = ['S.no', 'Patient name', 'Pneumonia or Normal']

# If file exists, read and get last serial number
if os.path.exists(output_file):
    df = pd.read_csv(output_file)
    sno = df.shape[0] + 1
else:
    df = pd.DataFrame(columns=output_cols)
    sno = 1

new_row = {'S.no': sno, 'Patient name': patient_name, 'Pneumonia or Normal': result}
df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
df.to_csv(output_file, index=False)


print(f"Result saved: {output_file}")
print(f"Entry: {sno}, {patient_name}, {result}")
