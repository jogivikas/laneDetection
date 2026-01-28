import cv2
import numpy as np
import tensorflow as tf

# ================= Load Model =================
model = tf.keras.models.load_model("lane_model.h5")

# ================= Load Video =================
cap = cv2.VideoCapture("road.mp4")

if not cap.isOpened():
    print("❌ Video not found")
    exit()

# ---------- helpers ----------
def make_line(h, x, y, vx, vy):
    """Convert fitLine output to drawable points"""
    y1 = h
    y2 = int(h * 0.6)
    if abs(vy) < 1e-6:
        return None
    x1 = int(x + (y1 - y) * vx / vy)
    x2 = int(x + (y2 - y) * vx / vy)
    return (x1, y1), (x2, y2)

# ================= Main Loop =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    center_x = w // 2

    # ================= Deep Learning Prediction =================
    img = cv2.resize(frame, (256, 256)) / 255.0
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img, verbose=0)[0]

    # ================= Binary Mask =================
    mask = (pred > 0.85).astype(np.uint8) * 255
    mask = cv2.resize(mask, (w, h))

    # ================= ROI (bottom half only) =================
    roi = np.zeros_like(mask)
    roi[int(h * 0.5):h, :] = 255
    mask = cv2.bitwise_and(mask, roi)

    # ================= Clean Mask =================
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # ================= Edges =================
    edges = cv2.Canny(mask, 50, 150)

    # ================= Contours =================
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    left_candidates = []
    right_candidates = []

    # ================= Collect lane candidates =================
    for cnt in contours:
        if cv2.contourArea(cnt) < 1200:
            continue

        vx, vy, x, y = cv2.fitLine(cnt, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy, x, y = vx.item(), vy.item(), x.item(), y.item()

        line = make_line(h, x, y, vx, vy)
        if line is None:
            continue

        slope = vx / vy

        # Left lane (negative slope, left half)
        if slope < -0.2 and x < center_x:
            left_candidates.append((abs(slope), line))

        # Right lane (positive slope, right half)
        elif slope > 0.2 and x > center_x:
            right_candidates.append((abs(slope), line))

    # ================= Pick best (strongest slope) =================
    output = frame.copy()

    if left_candidates:
        left_line = max(left_candidates, key=lambda t: t[0])[1]
        cv2.line(output, left_line[0], left_line[1], (0, 255, 0), 5)

    if right_candidates:
        right_line = max(right_candidates, key=lambda t: t[0])[1]
        cv2.line(output, right_line[0], right_line[1], (0, 255, 0), 5)

    # ================= Display =================
    cv2.imshow("Real-Time Lane Detection (Deep Learning)", output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
