import os
import shutil
import yaml
from ultralytics import YOLO

# --- RUTAS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "dataset", "images")
ORIGINAL_YAML_PATH = os.path.join(DATASET_ROOT, "data.yaml")
FIXED_YAML_PATH = os.path.join(DATASET_ROOT, "data_fixed.yaml")

# Directorios
TRAIN_DIR = os.path.join(DATASET_ROOT, "train")
VAL_DIR = os.path.join(DATASET_ROOT, "valid")
TEST_DIR = os.path.join(DATASET_ROOT, "test")

# Etiquetas
TRAIN_LABELS = os.path.join(TRAIN_DIR, "labels")
VAL_LABELS = os.path.join(VAL_DIR, "labels")

# Modelos
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def verify_paths():
    if os.path.exists(ORIGINAL_YAML_PATH): return True
    print(f"❌ Faltan archivos en {DATASET_ROOT}")
    return False

def fix_dataset_yaml():
    try:
        with open(ORIGINAL_YAML_PATH, 'r') as f: data = yaml.safe_load(f)
        
        # Rutas absolutas para evitar errores
        data['path'] = DATASET_ROOT
        data['train'] = os.path.join(TRAIN_DIR, "images")
        data['val'] = os.path.join(VAL_DIR, "images")
        data['test'] = os.path.join(TEST_DIR, "images")
        
        with open(FIXED_YAML_PATH, 'w') as f: yaml.dump(data, f)
        return FIXED_YAML_PATH
    except Exception as e:
        print(f"Error en YAML: {e}")
        return None

def clean_labels():
    print("🧹 Limpiando etiquetas...")
    for split_dir in [TRAIN_LABELS, VAL_LABELS,os.path.join(TEST_DIR, "labels")]:
        if not os.path.exists(split_dir): continue
        
        for label_file in os.listdir(split_dir):
            if not label_file.endswith(".txt"): continue
            filepath = os.path.join(split_dir, label_file)
            valid_lines = []
            modified = False
            try:
                with open(filepath, 'r') as f: lines = f.readlines()
                
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        try:
                            cls, x, y, w, h = map(float, parts)
                            # Filtro de seguridad para coordenadas
                            if w > 0.001 and h > 0.001 and 0 <= x <= 1 and 0 <= y <= 1:
                                valid_lines.append(line)
                            else: modified = True
                        except: modified = True
                    else: modified = True
                
                if modified:
                    with open(filepath, 'w') as f: f.writelines(valid_lines)
            except: pass

def train_yolo_model():
    print("\n🚀 ENTRENAMIENTO ESTABILIZADO (GTX 1650)")
    
    if not verify_paths(): return False
    clean_labels()
    yaml_file = fix_dataset_yaml()
    if not yaml_file: return False

    # Configuración conservadora para tu hardware
    epocas = 50
    batch_size = 8 

    print(f"⏳ Iniciando entrenamiento... (Epochs={epocas}, Batch={batch_size})")
    
    try:
        model = YOLO('yolov8s.pt') 
        
        results = model.train(
            data=yaml_file,
            epochs=epocas,
            imgsz=640,
            batch=batch_size,
            name='fall_detection_stable',
            patience=10,
            save=True,
            exist_ok=True,
            device=0, 
            verbose=True,
            seed=42,
            
            # === CONFIGURACIÓN CRÍTICA PARA GPU GTX 16xx (Anti-NaN) ===
            amp=False,           # Desactivar Mixed Precision
            half=False,          # Forzar float32 
            
            # === OPTIMIZADOR ===
            optimizer='auto',    # Usará SGD (más estable que AdamW)
            lr0=0.02,            # Tasa de aprendizaje ajustada para SGD
            
            workers=1,           
            cos_lr=True,
            fliplr=0.5,
            scale=0.5,
        )
        
        # === INICIO: MODIFICACIÓN AÑADIDA PARA EVALUAR EN TEST SET ===
        # Una vez finalizado el entrenamiento, se evalúa el mejor modelo ('best.pt')
        print("\n✅ ENTRENAMIENTO COMPLETO. INICIANDO EVALUACIÓN FINAL CON TEST SET.")
        model.val(
            data=yaml_file, 
            split='test', 
            # El resto de los parámetros de validación se toman de la configuración de train/defecto
        )
        # === FIN: MODIFICACIÓN AÑADIDA PARA EVALUAR EN TEST SET ===

        return True
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return False

def save_best_model():
    source = os.path.join(BASE_DIR, "runs", "detect", "fall_detection_stable", "weights", "best.pt")
    if os.path.exists(source):
        target = os.path.join(MODELS_DIR, "best_fall_model_stable.pt")
        shutil.copy(source, target)
        print(f"📦 Modelo guardado en: {target}")

if __name__ == "__main__":
    # Limpieza de carpeta runs antigua si existe
    runs_path = os.path.join(BASE_DIR, "runs", "detect", "fall_detection_stable")
    if os.path.exists(runs_path):
        try: shutil.rmtree(runs_path)
        except: pass

    if train_yolo_model():
        save_best_model()