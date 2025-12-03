# train_paquetes.py
# Entrenamiento de modelo YOLOv8 para detección de paquetes dañados
# Autor: Erick Sanabria

from ultralytics import YOLO

# 1️⃣ Cargar modelo base (nano = liviano y rápido para comenzar)
model = YOLO("yolov8n.pt")

# 2️⃣ Entrenar el modelo
results = model.train(
    data="data.yaml",        # Ruta al archivo YAML del dataset
    epochs=50,               # Número de iteraciones de entrenamiento
    imgsz=640,               # Tamaño de las imágenes
    batch=4,                 # Tamaño del lote (ajustar según RAM)
    name="paquetes_danados", # Nombre de la carpeta de resultados
    project="runs/detect",   # Carpeta donde se guardarán los resultados
    verbose=True             # Mostrar detalles en consola
)

# 3️⃣ Mostrar resumen de resultados al finalizar
print("\n✅ Entrenamiento completado.")
print("📁 Resultados guardados en: runs/detect/paquetes_danados/")
print("📦 Modelo final: runs/detect/paquetes_danados/weights/best.pt")
