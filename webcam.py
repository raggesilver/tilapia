# test_webcam.py
import cv2
from ultralytics.models.yolo import YOLO

Q_KEY = ord("q")

# Load your trained model
model = YOLO("runs/tilapia_detection2/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(1)

print("Press 'q' to quit")

run = True

while run:
    try:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
        results = model(frame, conf=0.62)  # 40% confidence threshold

        # Draw boxes and labels on frame
        annotated_frame = results[0].plot()

        # Check if tilapia detected
        if len(results[0].boxes) > 0:
            print("🐟 Tilápia detected!")
            # TODO: Trigger Arduino here

        # Display
        cv2.imshow("Tilapia Detection", annotated_frame)

        k = cv2.pollKey()

        # Quit on 'q'
        if k & 0xFF == Q_KEY:
            run = False
    except KeyboardInterrupt:
        run = False

cap.release()
cv2.destroyAllWindows()
