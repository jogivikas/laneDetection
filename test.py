import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("lane_model.h5")

# test image (dummy ya real)
img = cv2.imread("dataset/images/0.png")

resized = cv2.resize(img, (256,256)) / 255.0
input_img = np.expand_dims(resized, axis=0)

pred = model.predict(input_img)[0]

mask = (pred > 0.5).astype(np.uint8) * 255
mask = cv2.resize(mask, (img.shape[1], img.shape[0]))

output = img.copy()
output[mask == 255] = [0, 255, 0]   # ✅ FIXED LINE

cv2.imshow("Lane Detection Output", output)
cv2.waitKey(0)
cv2.destroyAllWindows()
