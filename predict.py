import cv2
import numpy as np
from tensorflow.keras.models import load_model

# load trained model

model = load_model("colorizer_model.h5", compile=False)

# read input image

img = cv2.imread("test.jpg")

img = cv2.resize(img,(256,256))

lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

L = lab[:,:,0]

L = L / 255.0

L = L.reshape(1,256,256,1)

# predict AB channels

ab = model.predict(L)

ab = ab[0] * 255

lab[:,:,1:] = ab

color_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

cv2.imwrite("result.jpg",color_img)

print("Colorized image saved as result.jpg")
