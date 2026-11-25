import cv2
import time

CAMERA_INDEX = 3
TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
TARGET_FPS = 30

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Camera opened: {actual_w}x{actual_h} @ {actual_fps:.0f}fps")
print("Press 'q' to quit, 's' to save a frame")

frame_count = 0
t0 = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame_count += 1
    elapsed = time.time() - t0
    live_fps = frame_count / elapsed if elapsed > 0 else 0

    cv2.putText(frame, f"FPS: {live_fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("D435 - press q to quit", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        path = f"d435_capture_{frame_count}.jpg"
        cv2.imwrite(path, frame)
        print(f"Saved {path}")

cap.release()
cv2.destroyAllWindows()
print(f"Done. Average FPS: {frame_count / (time.time() - t0):.1f}")
