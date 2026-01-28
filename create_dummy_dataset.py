import cv2, numpy as np, os

os.makedirs("dataset/images", exist_ok=True)
os.makedirs("dataset/masks", exist_ok=True)

for i in range(10):
    img = np.zeros((256,256,3), dtype=np.uint8)
    mask = np.zeros((256,256), dtype=np.uint8)

    cv2.line(img, (100,256), (120,0), (255,255,255), 5)
    cv2.line(img, (160,256), (140,0), (255,255,255), 5)

    cv2.line(mask, (100,256), (120,0), 255, 5)
    cv2.line(mask, (160,256), (140,0), 255, 5)

    cv2.imwrite(f"dataset/images/{i}.png", img)
    cv2.imwrite(f"dataset/masks/{i}.png", mask)

print("✅ Dummy dataset created")
