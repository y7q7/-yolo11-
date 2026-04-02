from ultralytics import YOLO
import cv2

model = YOLO(r"D:/deeplearning/ultralytics-8.3.163/yolo11m.pt")

results = model(
    source=0,
    stream=True,
)

for result in results:
    plotted = result.plot()
    cv2.imshow("YOLO Inference", plotted)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
