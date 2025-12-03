"""
app.py - Aplicación Streamlit para detección de paquetes dañados en videos.

Este módulo implementa una interfaz gráfica que permite:
- Cargar videos.
- Procesarlos frame a frame con YOLO.
- Detectar paquetes dañados con confianza >= 80%.
- Guardar los frames positivos en la carpeta /daños_encontrados.

Autor: Erick Sanabria
"""

import streamlit as st
import cv2
import os
from ultralytics import YOLO
from datetime import datetime

# ----------------------------
# CONFIGURACIÓN DEL SISTEMA
# ----------------------------

MODEL_PATH = "runs/detect/paquetes_danados6/weights/best.pt"
OUTPUT_DIR = "daños_encontrados"

# Crear carpeta de salida si no existe
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Cargar modelo YOLO entrenado
model = YOLO(MODEL_PATH)

# Título de la aplicación
st.title("🎥 Detección de Paquetes Dañados en Video (Umbral 80%)")


def procesar_video(video_path: str):
    """
    Procesa un video frame a frame utilizando el modelo YOLO.

    Args:
        video_path (str): Ruta del video cargado.

    Returns:
        None. Muestra el video procesado y guarda frames detectados.
    """

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    progress_bar = st.progress(0)
    st_frame = st.empty()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        damage_detected = False

        # --- Detección YOLO ---
        results = model(frame, conf=0.01)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf_score = float(box.conf[0])

                # Clase 0 = paquete dañado
                if cls == 0 and conf_score >= 0.80:
                    damage_detected = True
                    x1, y1, x2, y2 = box.xyxy[0]
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                    cv2.putText(frame, f"Daño {conf_score:.2f}", (int(x1), int(y1)-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # --- Guardar frame si hay daño ---
        if damage_detected:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_file = f"{OUTPUT_DIR}/frame_daño_{timestamp}.jpg"
            cv2.imwrite(output_file, frame)

        # --- Mostrar video en pantalla ---
        st_frame.image(frame, channels="BGR", use_column_width=True)

        # --- Barra de progreso ---
        progress_bar.progress(frame_count / total_frames)

    cap.release()
    st.success("Procesamiento completado 🎉")
    st.info(f"Frames detectados guardados en: **{OUTPUT_DIR}/**")


# ----------------------------
# SUBIR VIDEO DESDE STREAMLIT
# ----------------------------

uploaded_video = st.file_uploader("Sube tu video collage", type=["mp4", "avi", "mov"])

if uploaded_video:
    video_temp = "input_video.mp4"

    # Guardar archivo temporal
    with open(video_temp, "wb") as f:
        f.write(uploaded_video.getbuffer())

    st.success("Video cargado. Iniciando detección...")
    procesar_video(video_temp)
