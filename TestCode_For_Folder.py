import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import pandas as pd
import os

# Load the saved model
model = tf.keras.models.load_model('D:\\Final Year Project\\Trained model\\model.h5')

def predict_pneumonia(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    prediction = model.predict(img_array)
    return "Pneumonia" if prediction[0][0] > 0.3 else "Normal"

# Example: Set folder containing test images
input_folder = 'D:\\Final Year Project\\Output\\Test_multiple_images' #used \\ because \ read as delimeter so we put \\
output_file = 'D:\\Final Year Project\\Output\\test_results.csv'
output_cols = ['S.no', 'Patient name', 'Pneumonia or Normal']

# Create or load DataFrame
if os.path.exists(output_file):
    df = pd.read_csv(output_file)
    sno = df.shape[0] + 1
else:
    df = pd.DataFrame(columns=output_cols)
    sno = 1

# Batch prediction: for every image file in folder
for subdir, dirs, files in os.walk(input_folder):
    for fname in files:
        if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(subdir, fname)
            class_name = os.path.basename(subdir)
            patient_name = f"{class_name}_{os.path.splitext(fname)[0]}"
            result = predict_pneumonia(img_path)
            new_row = {'S.no': sno, 'Patient name': patient_name, 'Pneumonia or Normal': result}
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            print(f"Entry: {sno}, {patient_name}, {result}")
            sno += 1

df.to_csv(output_file, index=False)
print(f"Results saved: {output_file}")
