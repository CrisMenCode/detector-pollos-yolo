# Detección de pollos de engorde con YOLO

El programa usa OpenCV para capturar cada fotograma de la cámara y un detector ajustado a partir de YOLO11n para localizar pollos de engorde, identificados como `broiler`. La ventana muestra un recuadro, la clase y la confianza de cada detección.

## Ejecutar la detección

Se requiere Python 3.14, una cámara y una sesión gráfica para abrir la ventana de OpenCV. Ejecuta estos comandos desde la carpeta que contiene este README.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python runs/detectar_camara.py
```

En Windows, activa el entorno con `.\.venv\Scripts\Activate.ps1` en PowerShell. El script abre la cámara con índice `0` y carga `runs/detect/train/weights/best.pt`. Usa `--camara 1` para elegir otro dispositivo o `--modelo ruta/al/modelo.pt` para cargar otros pesos. Pulsa **Q** para cerrar la ventana y liberar la cámara.

## Datos y resultados

El dataset Cobb500 Broilers v3 contiene 960 imágenes de entrenamiento, 40 de validación y 40 de prueba. Su única clase es `broiler`, con identificador `0`. El export de Roboflow incluye el crédito y la licencia CC BY 4.0. [Cobb500 Broilers v3](https://universe.roboflow.com/thesis-project-oaap4/cobb500-broilers/dataset/3)

El registro conserva 16 épocas. En la última época registrada, la validación obtuvo un mAP@0.50 de 0,995 y un mAP@0.50:0.95 de 0,866. Consulta el archivo de configuración y el historial para ver los parámetros y resultados por época. [Configuración](runs/detect/train/args.yaml) · [Resultados](runs/detect/train/results.csv)

## Informe y evidencia

[Informe técnico](docs/informe-tecnico.docx) · [Captura de la prueba con cámara](docs/deteccion-camara.png)
