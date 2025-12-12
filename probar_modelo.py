import cv2
import os
from ultralytics import YOLO

# --- CONFIGURACIÓN ---
# 1. Definir la ruta donde se guardó tu modelo entrenado
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_fall_model_stable.pt")

# Verificamos que el modelo exista
if not os.path.exists(MODEL_PATH):
    print(f"❌ ERROR: No se encuentra el modelo en: {MODEL_PATH}")
    print("Asegúrate de haber ejecutado la función 'save_best_model' o busca el archivo .pt manualmente.")
    exit()

print(f"✅ Cargando modelo desde: {MODEL_PATH}")

# 2. Cargar el modelo
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"❌ Error al cargar el modelo: {e}")
    exit()

# 3. Iniciar la cámara web (0 suele ser la cámara por defecto de la laptop)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ No se pudo abrir la cámara web.")
    exit()

print("\n📷 Iniciando cámara... Presiona 'Q' para salir.")

# --- BUCLE PRINCIPAL ---
while True:
    # Leer un frame de la cámara
    ret, frame = cap.read()
    if not ret:
        print("❌ Error al leer el frame.")
        break

    # --- INFERENCIA ---
    # Aquí es donde ocurre la magia. 'conf=0.5' significa que solo muestre detecciones
    # con más del 50% de seguridad. Puedes bajarlo a 0.25 si no detecta nada.
    results = model.predict(frame, conf=0.5, verbose=False)

    # El resultado contiene la imagen ya dibujada con las cajas
    annotated_frame = results[0].plot()

    # Mostrar la imagen en una ventana
    cv2.imshow("Prueba de Modelo YOLO - Presiona Q para salir", annotated_frame)

    # Salir si se presiona la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Limpieza
cap.release()
cv2.destroyAllWindows()
print("👋 Programa finalizado.")