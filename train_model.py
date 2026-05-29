import cv2
import numpy as np
import os
# folder containing images
path = "C:/Users/sucha/OneDrive/Desktop/image_colourizer/Dataset/val_256/train_samples"
images = []
limit = 6000
files = os.listdir(path)
for i, file in enumerate(files):
    if i >= limit:
        break
    img_path = os.path.join(path, file)
    img = cv2.imread(img_path)
    if img is None:
        continue
    img = cv2.resize(img,(256,256))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    images.append(img)
images = np.array(images)

print("Total images loaded:", len(images))

images = images.astype("float32")

images /= 255.0

L_channel = images[:,:,:,0]
AB_channels = images[:,:,:,1:3]

L_channel = L_channel.reshape(len(L_channel),256,256,1)

print("Input shape:", L_channel.shape)
print("Output shape:", AB_channels.shape)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2
model = Sequential()

model.add(Conv2D(64,(3,3),activation='relu',padding='same',input_shape=(256,256,1)))
model.add(Conv2D(64,(3,3),activation='relu',padding='same'))
model.add(Conv2D(32,(3,3),activation='relu',padding='same'))
model.add(Conv2D(2,(3,3),activation='sigmoid',padding='same'))

model.compile(optimizer='adam',loss='mse')

print("Model created successfully")
model.fit(L_channel, AB_channels,
          batch_size=16,
          epochs=30)
model.save("colorizer_model.h5")

print("Model saved!")