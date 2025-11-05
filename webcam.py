# webcam.py
import cv2
import serial
import time
import os
import logging
from ultralytics.models.yolo import YOLO


logging.getLogger('ultralytics').setLevel(logging.WARNING)
os.environ['YOLO_VERBOSE'] = 'False'
cv2.setLogLevel(0)

Q_KEY = ord("q")

# Serial configuration
ARDUINO_PORT = "/dev/cu.usbserial-RCBB_3HSQLV"  # Change this to your Arduino's port
BAUD_RATE = 9600

# Timing thresholds
OPEN_THRESHOLD = 2.0      # seconds - detect fish for 2s before opening
CLOSE_THRESHOLD = 5.0     # seconds - no fish for 5s before closing
DISAPPEAR_THRESHOLD = 1.0 # seconds - fish must be gone for 1s to count as "disappeared"

# Load your trained model
model = YOLO("runs/tilapia_detection2/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(1)

# Connect to Arduino
try:
    arduino = serial.Serial(ARDUINO_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)  # Wait for Arduino to reset after serial connection
    arduino.reset_input_buffer()  # Clear any startup messages
    print("✓ Connected to Arduino")
except Exception as e:
    print(f"✗ Failed to connect to Arduino: {e}")
    print("Running in demo mode (no gate control)")
    arduino = None

print("Press 'q' to quit")

# State tracking
gate_open = False
fish_detected = False
last_detection_time = None
last_no_detection_time = None
first_no_detection_time = None  # Track when we first stopped seeing fish

run = True

while run:
    try:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
        results = model(frame, conf=0.62)

        # Draw boxes and labels on frame
        annotated_frame = results[0].plot()

        current_time = time.time()
        has_fish = len(results[0].boxes) > 0

        if has_fish:
            # Fish detected
            if not fish_detected:
                # First detection after a gap
                fish_detected = True
                last_detection_time = current_time
                print("🐟 Tilápia detected!")
            
            # Check if we should open the gate
            if not gate_open and last_detection_time and \
               (current_time - last_detection_time) >= OPEN_THRESHOLD:
                print("⏱️  Fish present for 2s - Opening gate...")
                if arduino:
                    arduino.write(b"OPEN\n")
                    response = arduino.readline().decode('utf-8').strip()
                    print(f"Arduino: {response}")
                gate_open = True
            
            # Reset the "no detection" timers since we see fish again
            last_no_detection_time = None
            first_no_detection_time = None
        
        else:
            # No fish detected in this frame
            if fish_detected:
                # Start tracking the disappearance
                if first_no_detection_time is None:
                    first_no_detection_time = current_time
                
                # Only mark as "disappeared" after threshold
                if (current_time - first_no_detection_time) >= DISAPPEAR_THRESHOLD:
                    fish_detected = False
                    last_no_detection_time = current_time
                    first_no_detection_time = None
                    print("👻 Tilápia disappeared")
            
            # Check if we should close the gate
            if gate_open and last_no_detection_time and \
               (current_time - last_no_detection_time) >= CLOSE_THRESHOLD:
                print("⏱️  No fish for 5s - Closing gate...")
                if arduino:
                    arduino.write(b"CLOSE\n")
                    response = arduino.readline().decode('utf-8').strip()
                    print(f"Arduino: {response}")
                gate_open = False
                last_no_detection_time = None

        # Display gate status on frame
        status_text = f"Gate: {'OPEN' if gate_open else 'CLOSED'}"
        cv2.putText(annotated_frame, status_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if gate_open else (0, 0, 255), 2)

        # Display
        cv2.imshow("Tilapia Detection", annotated_frame)

        k = cv2.pollKey()

        # Quit on 'q'
        if k & 0xFF == Q_KEY:
            run = False
    except KeyboardInterrupt:
        run = False

# Cleanup
if arduino:
    # Ensure gate is closed before exiting
    if gate_open:
        print("Closing gate before exit...")
        arduino.write(b"CLOSE\n")
    arduino.close()

cap.release()
cv2.destroyAllWindows()
