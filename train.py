import os, cv2, numpy as np
from model.unet import build_unet

def load_data(img_dir, mask_dir):
    X, Y = [], []
    for f in os.listdir(img_dir):
        img = cv2.imread(os.path.join(img_dir, f))
        img = cv2.resize(img, (256,256)) / 255.0

        mask = cv2.imread(os.path.join(mask_dir, f), 0)
        mask = cv2.resize(mask, (256,256)) / 255.0
        mask = np.expand_dims(mask, axis=-1)

        X.append(img)
        Y.append(mask)

    return np.array(X), np.array(Y)

X, Y = load_data("dataset/images", "dataset/masks")

model = build_unet()
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(X, Y, epochs=5, batch_size=2)
model.save("lane_model.h5")

print("✅ Training Complete & Model Saved")
