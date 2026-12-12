import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO


MODELO_PREDETERMINADO = Path(__file__).resolve().parent / "detect/train/weights/best.pt"
VENTANA = "Deteccion con YOLO | Q para salir"


def detectar_con_camara(modelo: YOLO, indice_camara: int) -> None:
    camara = cv2.VideoCapture(indice_camara)
    try:
        if not camara.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara {indice_camara}.")

        cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
        try:
            while True:
                capturado, cuadro = camara.read()
                if not capturado:
                    raise RuntimeError(f"No se pudo leer el video de la cámara {indice_camara}.")

                resultado = modelo.predict(cuadro, verbose=False)[0]
                cuadro_anotado = resultado.plot(boxes=True, labels=True, conf=True)
                cv2.imshow(VENTANA, cuadro_anotado)

                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), ord("Q")):
                    break
        finally:
            cv2.destroyAllWindows()
    finally:
        camara.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Detecta objetos en vivo con YOLO y OpenCV.")
    parser.add_argument("--camara", type=int, default=0, help="Índice de la cámara (0 por defecto).")
    parser.add_argument("--modelo", type=Path, default=MODELO_PREDETERMINADO, help="Ruta al archivo .pt.")
    args = parser.parse_args()

    if not args.modelo.is_file():
        parser.error(f"No se encontró el archivo del modelo: {args.modelo}")

    try:
        modelo = YOLO(str(args.modelo))
        detectar_con_camara(modelo, args.camara)
    except (RuntimeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
