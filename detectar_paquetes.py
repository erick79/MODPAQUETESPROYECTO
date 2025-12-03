from ultralytics import YOLO
import cv2

# Cargar el modelo entrenado
model = YOLO(r"runs\detect\paquetes_danados6\weights\best.pt")
#runs/detect/paquetes_danados/weights/best.pt

# Realizar la detección en una imagen
results = model.predict(source=r"imgpruebas\paquete_1023.jpg", conf=0.5, save=True)

# Mostrar la imagen con los resultados
for r in results:
    # Convertir el resultado a una imagen de OpenCV
    img = r.plot()  
    cv2.imshow("Detección de Paquete Dañado", img)
    
    # Esperar hasta que se presione una tecla
    cv2.waitKey(0)

cv2.destroyAllWindows()
