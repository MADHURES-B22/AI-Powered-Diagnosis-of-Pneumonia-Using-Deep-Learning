import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator


#Build the CNN model.
IMG_SIZE = (224, 224, 3)

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=IMG_SIZE),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])
model.summary()

# Train generator
train_datagen = ImageDataGenerator(rescale=1./255)
train_generator = train_datagen.flow_from_directory(
    r'D:\Final Year Project\Medical image analysis\chest_xray\Datasets\Train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

# Validation generator
val_datagen = ImageDataGenerator(rescale=1./255)
val_generator = val_datagen.flow_from_directory(
    r'D:\Final Year Project\Medical image analysis\chest_xray\Datasets\Val',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)


history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=15
)


model.save(r'D:\Final Year Project\Trained model\model.h5')

