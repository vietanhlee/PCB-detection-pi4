from ultralytics import YOLO    
import cv2
import time

model = YOLO("best_int8.onnx")  # load a custom model      

cam = cv2.VideoCapture(0)

# Biến để tính FPS
prev_time = 0
fps = 0

while True:
    ret, frame = cam.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    # Tính FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time

    # YOLO prediction
    results = model.predict(frame, conf=0.3, verbose=False)
    annotated_frame = results[0].plot()

    # Hiển thị FPS lên frame
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (10, 30),  # Vị trí (x, y)
        cv2.FONT_HERSHEY_SIMPLEX,
        1,  # Font size
        (0, 255, 0),  # Màu xanh lá (BGR)
        2,  # Độ dày
        cv2.LINE_AA
    )

    cv2.imshow("Webcam", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()