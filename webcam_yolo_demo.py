"""
Demostracion en vivo con camara web usando YOLOv8 (Proyecto 5).
Requisitos locales: pip install ultralytics opencv-python
Presiona 'q' para cerrar la ventana.
"""

import time
import cv2
from ultralytics import YOLO


def main() -> None:
    # Cargar modelo preentrenado ligero (n = nano, ideal para tiempo real)
    model = YOLO("yolov8n.pt")

    # Abrir la camara web principal (indice 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la camara web (indice 0).")

    prev_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Ejecutar deteccion con umbral de confianza 0.45
            results = model.predict(frame, conf=0.45, verbose=False)
            annotated = results[0].plot()

            # Calcular FPS reales
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )

            cv2.imshow("Proyecto 5 - YOLOv8 Camara Web (presiona q para salir)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
