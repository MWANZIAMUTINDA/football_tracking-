import cv2
from ultralytics import YOLO

# Load model
model = YOLO("yolo11n.pt")

BALL_CLASS = 32  # COCO class for sports ball

cap = cv2.VideoCapture("salah2.mp4")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Detect only sports balls
    results = model.predict(
        frame,
        classes=[BALL_CLASS],
        conf=0.35,
        verbose=False
    )

    boxes = results[0].boxes

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Ball {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow("Ball Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()