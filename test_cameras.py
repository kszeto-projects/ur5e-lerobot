import cv2

print("Scanning for cameras...")

found = []
for i in range(6):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            print(f"  Camera index {i}: {w}x{h} @ {fps:.0f}fps")
            found.append(i)
        cap.release()

if not found:
    print("No cameras found.")
else:
    print(f"\nFound {len(found)} camera(s) at indices: {found}")
    print(f"\nSaving test frames...")
    for i in found:
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # Flush buffer
        for _ in range(5):
            cap.read()
        ret, frame = cap.read()
        if ret:
            path = f"camera_{i}_test.jpg"
            cv2.imwrite(path, frame)
            print(f"  Saved {path}")
        cap.release()
