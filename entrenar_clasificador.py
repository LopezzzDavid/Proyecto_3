"""
Script para entrenar el clasificador de elementos de laboratorio
Utiliza MediaPipe Image Embedder para extraer características
y Scikit-learn para clasificar las 10 categorías
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import json
import urllib.request

# ============================================================================
# CONFIGURACIÓN INICIAL
# ============================================================================

# Ruta donde está tu carpeta dataset con las 10 subcarpetas
DATASET_PATH = "scraping"

# Ruta donde se guardará el modelo entrenado
MODEL_PATH = "modelos"

# Clases de elementos de laboratorio (deben coincidir con los nombres de las carpetas)
CLASES = [
    "analizador_de_espectro",
    "analizador_de_red",
    "motor_monofasico",
    "fuente_de_alimentación_regulable",
    "generador_de_señales",
    "multimetro_digital",
    "osciloscopio",
    "pinza_amperimetrica",
    "puntas_de_osciloscopio",
    "tarjeta_raspberri_pi_3"
]

# Tamaño al que se redimensionarán las imágenes
IMG_SIZE = (224, 224)

# URL del modelo de MediaPipe Image Embedder
# Este modelo está pre-entrenado y nos dará embeddings de 1024 dimensiones
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite"
MODEL_FILE = "mobilenet_v3_small.tflite"

print("=" * 70)
print("ENTRENAMIENTO CON MEDIAPIPE IMAGE EMBEDDER")
print("=" * 70)

# ============================================================================
# FUNCIÓN: DESCARGAR MODELO DE MEDIAPIPE
# ============================================================================

def descargar_modelo_mediapipe():
    """
    Descarga el modelo de MediaPipe Image Embedder si no existe
    
    El Image Embedder convierte imágenes en vectores de características (embeddings)
    que capturan información semántica de la imagen
    """
    if not os.path.exists(MODEL_FILE):
        print(f"\n📥 Descargando modelo de MediaPipe...")
        print(f"   URL: {MODEL_URL}")
        
        try:
            # urllib.request.urlretrieve descarga un archivo desde una URL
            # Parámetros:
            #   - url: dirección del archivo a descargar
            #   - filename: nombre con el que se guardará localmente
            urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
            print(f"✓ Modelo descargado: {MODEL_FILE}")
        except Exception as e:
            print(f"❌ Error al descargar el modelo: {e}")
            print("\n💡 Solución alternativa:")
            print("   Descarga manualmente desde:")
            print(f"   {MODEL_URL}")
            print(f"   Y guárdalo como: {MODEL_FILE}")
            raise
    else:
        print(f"\n✓ Modelo encontrado: {MODEL_FILE}")

# ============================================================================
# CLASE: EXTRACTOR DE CARACTERÍSTICAS CON MEDIAPIPE
# ============================================================================

class MediaPipeEmbedder:
    """
    Clase que utiliza MediaPipe Image Embedder para extraer características
    de las imágenes
    """
    
    def __init__(self, model_path):
        """
        Constructor: inicializa el Image Embedder de MediaPipe
        
        Parámetros:
            model_path: ruta al archivo .tflite del modelo
        """
        print("\n🎯 Inicializando MediaPipe Image Embedder...")
        
        # Configurar las opciones base para MediaPipe
        # BaseOptions contiene configuraciones generales como la ruta del modelo
        base_options = python.BaseOptions(model_asset_path=model_path)
        
        # Configurar las opciones específicas del Image Embedder
        # ImageEmbedderOptions configura parámetros específicos de embeddings
        options = vision.ImageEmbedderOptions(
            base_options=base_options,
            # quantize: si True, usa cuantización para reducir tamaño (pero menos precisión)
            quantize=False,
            # l2_normalize: normaliza los embeddings usando norma L2
            # Esto hace que todos los vectores tengan magnitud 1
            l2_normalize=True
        )
        
        # Crear el Image Embedder con las opciones configuradas
        # ImageEmbedder es el objeto que extraerá características de las imágenes
        self.embedder = vision.ImageEmbedder.create_from_options(options)
        
        print("✓ MediaPipe Image Embedder inicializado correctamente")
    
    def extraer_embedding(self, imagen_path):
        """
        Extrae el embedding (vector de características) de una imagen
        
        Un embedding es una representación numérica de alto nivel de la imagen
        que captura su contenido semántico en un vector de dimensión fija
        
        Parámetros:
            imagen_path: string con la ruta completa de la imagen
        
        Retorna:
            numpy array con el embedding (vector de características)
            o None si hay error
        """
        try:
            # Leer la imagen usando OpenCV
            # cv2.imread carga la imagen desde el disco
            imagen_bgr = cv2.imread(imagen_path)
            
            # Verificar que la imagen se leyó correctamente
            if imagen_bgr is None:
                print(f"⚠️  Error al leer: {imagen_path}")
                return None
            
            # MediaPipe requiere imágenes en formato RGB (no BGR como OpenCV)
            # cv2.cvtColor convierte entre espacios de color
            # COLOR_BGR2RGB invierte el orden de los canales
            imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
            
            # Crear un objeto mp.Image desde el array numpy
            # MediaPipe requiere sus propias estructuras de datos
            # mp.Image es el formato de imagen que MediaPipe entiende
            # image_format especifica que usamos uint8 (0-255)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=imagen_rgb
            )
            
            # Extraer el embedding usando MediaPipe
            # embed() procesa la imagen y devuelve sus características
            resultado_embedding = self.embedder.embed(mp_image)
            
            # El resultado contiene una lista de embeddings
            # Tomamos el primer (y único) embedding
            # embedding.embedding es el vector de características propiamente dicho
            embedding = resultado_embedding.embeddings[0].embedding
            
            # Convertir a numpy array para facilitar operaciones
            embedding_array = np.array(embedding)
            
            return embedding_array
            
        except Exception as e:
            print(f"⚠️  Error al procesar {imagen_path}: {e}")
            return None
    
    def __del__(self):
        """
        Destructor: cierra el embedder al eliminar el objeto
        """
        # Cerrar el embedder de MediaPipe para liberar recursos
        if hasattr(self, 'embedder'):
            self.embedder.close()

# ============================================================================
# FUNCIÓN: CARGAR DATASET CON MEDIAPIPE
# ============================================================================

def cargar_dataset_con_mediapipe(embedder):
    """
    Carga todas las imágenes del dataset y extrae sus embeddings usando MediaPipe
    
    Parámetros:
        embedder: instancia de MediaPipeEmbedder para extraer características
    
    Retorna:
        X: array numpy con los embeddings de todas las imágenes
        y: array numpy con las etiquetas de clase
        nombres_clases: lista con los nombres de las clases
    """
    
    # Listas para almacenar embeddings (X) y etiquetas (y)
    X = []  # Embeddings extraídos por MediaPipe
    y = []  # Índice de clase (0-9)
    
    print("\n📂 Extrayendo embeddings con MediaPipe Image Embedder...")
    print("-" * 70)
    
    # Recorrer cada clase (cada carpeta)
    for idx_clase, nombre_clase in enumerate(CLASES):
        
        # Construir ruta completa de la carpeta
        # os.path.join une rutas de forma compatible con el sistema operativo
        carpeta_clase = os.path.join(DATASET_PATH, nombre_clase)
        
        # Verificar que la carpeta existe
        if not os.path.exists(carpeta_clase):
            print(f"⚠️  Carpeta no encontrada: {carpeta_clase}")
            continue
        
        # Contador para esta clase
        imagenes_procesadas = 0
        imagenes_error = 0
        
        # Obtener lista de archivos en la carpeta
        # os.listdir devuelve una lista con todos los nombres de archivos
        archivos = os.listdir(carpeta_clase)
        
        # Procesar cada archivo
        for archivo in archivos:
            
            # Construir ruta completa del archivo
            ruta_imagen = os.path.join(carpeta_clase, archivo)
            
            # Verificar que sea un archivo de imagen por su extensión
            # lower() convierte a minúsculas para comparación sin distinción
            # endswith() verifica si el string termina con alguna extensión
            if archivo.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                
                # Extraer embedding usando MediaPipe
                embedding = embedder.extraer_embedding(ruta_imagen)
                
                # Si se extrajo correctamente el embedding
                if embedding is not None:
                    # Agregar embedding a la lista X
                    X.append(embedding)
                    
                    # Agregar etiqueta de clase a la lista y
                    # idx_clase es el índice numérico de la clase (0-9)
                    y.append(idx_clase)
                    
                    imagenes_procesadas += 1
                else:
                    imagenes_error += 1
        
        # Mostrar estadísticas de esta clase
        print(f"✓ {nombre_clase}:")
        print(f"  • Procesadas: {imagenes_procesadas}")
        if imagenes_error > 0:
            print(f"  • Errores: {imagenes_error}")
    
    print("-" * 70)
    print(f"✓ Total de imágenes procesadas exitosamente: {len(X)}")
    
    # Convertir listas a arrays de NumPy
    # NumPy arrays son más eficientes para operaciones matemáticas
    X = np.array(X)
    y = np.array(y)
    
    # Mostrar información de los datos
    print(f"✓ Dimensión de embeddings: {X.shape}")
    print(f"  • Número de muestras: {X.shape[0]}")
    print(f"  • Dimensión de cada embedding: {X.shape[1]}")
    
    return X, y, CLASES

# ============================================================================
# FUNCIÓN: ENTRENAR EL MODELO
# ============================================================================

def entrenar_modelo(X, y):
    """
    Entrena un clasificador Random Forest con los embeddings de MediaPipe
    
    Parámetros:
        X: embeddings extraídos por MediaPipe
        y: etiquetas de clase
    
    Retorna:
        modelo: clasificador entrenado
        X_test: datos de prueba
        y_test: etiquetas de prueba
    """
    
    print("\n🎯 Entrenando clasificador Random Forest...")
    print("-" * 70)
    
    # Dividir dataset en entrenamiento (80%) y prueba (20%)
    # train_test_split realiza la división de forma aleatoria
    # Parámetros:
    #   - X, y: datos y etiquetas a dividir
    #   - test_size: proporción para prueba (0.2 = 20%)
    #   - random_state: semilla para reproducibilidad
    #   - stratify: mantiene proporción de clases en ambos conjuntos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    print(f"📊 Conjunto de entrenamiento: {len(X_train)} muestras")
    print(f"📊 Conjunto de prueba: {len(X_test)} muestras")
    
    # Crear clasificador Random Forest
    # Random Forest es un ensemble de árboles de decisión
    # Parámetros:
    #   - n_estimators: número de árboles en el bosque
    #   - max_depth: profundidad máxima de cada árbol
    #   - min_samples_split: mínimo de muestras para dividir un nodo
    #   - min_samples_leaf: mínimo de muestras en una hoja
    #   - random_state: semilla para reproducibilidad
    #   - n_jobs: número de trabajos paralelos (-1 = usar todos los cores)
    #   - verbose: nivel de verbosidad durante entrenamiento
    modelo = RandomForestClassifier(
        n_estimators=200,        # 200 árboles (más árboles = mejor pero más lento)
        max_depth=30,            # Profundidad máxima de 30 niveles
        min_samples_split=5,     # Mínimo 5 muestras para dividir
        min_samples_leaf=2,      # Mínimo 2 muestras en hoja
        random_state=42,
        n_jobs=-1,               # Usar todos los procesadores
        verbose=1                # Mostrar progreso
    )
    
    print("\n⏳ Entrenando modelo...")
    print("   (Esto puede tomar varios minutos dependiendo de tu CPU)")
    
    # Entrenar el modelo
    # fit() ajusta el modelo a los datos de entrenamiento
    modelo.fit(X_train, y_train)
    
    print("✓ Entrenamiento completado")
    
    return modelo, X_test, y_test

# ============================================================================
# FUNCIÓN: EVALUAR EL MODELO
# ============================================================================

def evaluar_modelo(modelo, X_test, y_test, nombres_clases):
    """
    Evalúa el rendimiento del modelo entrenado
    
    Parámetros:
        modelo: clasificador entrenado
        X_test: embeddings de prueba
        y_test: etiquetas verdaderas de prueba
        nombres_clases: nombres de las clases
    
    Retorna:
        precision: precisión del modelo (0-1)
    """
    
    print("\n📈 Evaluando el modelo...")
    print("-" * 70)
    
    # Hacer predicciones sobre el conjunto de prueba
    # predict() devuelve las clases predichas
    y_pred = modelo.predict(X_test)
    
    # Calcular la precisión (accuracy)
    # score() calcula la proporción de predicciones correctas
    precision = modelo.score(X_test, y_test)
    
    print(f"\n🎯 PRECISIÓN DEL MODELO: {precision * 100:.2f}%")
    
    # Interpretación de la precisión
    if precision >= 0.90:
        print("   ⭐⭐⭐ Excelente rendimiento!")
    elif precision >= 0.80:
        print("   ⭐⭐ Muy buen rendimiento")
    elif precision >= 0.70:
        print("   ⭐ Buen rendimiento")
    else:
        print("   ⚠️  Considera agregar más imágenes o ajustar parámetros")
    
    # Reporte de clasificación detallado
    # classification_report muestra métricas por clase:
    #   - precision: de las predicciones de esta clase, cuántas son correctas
    #   - recall: de todas las muestras de esta clase, cuántas se detectaron
    #   - f1-score: media armónica de precision y recall
    #   - support: número de muestras de esta clase
    print("\n📊 Reporte de clasificación detallado:")
    print("-" * 70)
    reporte = classification_report(
        y_test, 
        y_pred, 
        target_names=nombres_clases,
        digits=3  # 3 decimales de precisión
    )
    print(reporte)
    
    # Matriz de confusión
    # Muestra cómo se confunden las clases entre sí
    # matriz[i][j] = número de veces que clase i fue predicha como clase j
    print("\n🔢 Matriz de confusión:")
    print("-" * 70)
    print("(Filas = Clase real, Columnas = Clase predicha)")
    matriz = confusion_matrix(y_test, y_pred)
    print(matriz)
    
    # Análisis de errores más comunes
    print("\n🔍 Análisis de errores:")
    print("-" * 70)
    errores_encontrados = False
    
    for i in range(len(nombres_clases)):
        for j in range(len(nombres_clases)):
            # Si i != j, son confusiones (errores)
            if i != j and matriz[i][j] > 0:
                errores_encontrados = True
                print(f"  • '{nombres_clases[i]}' confundido con '{nombres_clases[j]}': "
                      f"{matriz[i][j]} veces")
    
    if not errores_encontrados:
        print("  ✓ ¡No se encontraron confusiones! Perfecto.")
    
    return precision

# ============================================================================
# FUNCIÓN: GUARDAR EL MODELO Y CONFIGURACIÓN
# ============================================================================

def guardar_modelo(modelo, nombres_clases, precision):
    """
    Guarda el modelo entrenado y su configuración
    
    Parámetros:
        modelo: clasificador entrenado
        nombres_clases: lista de nombres de clases
        precision: precisión alcanzada
    """
    
    # Crear carpeta 'modelos' si no existe
    # os.makedirs crea el directorio
    # exist_ok=True no da error si ya existe
    os.makedirs(MODEL_PATH, exist_ok=True)
    
    print("\n💾 Guardando modelo y configuración...")
    print("-" * 70)
    
    # 1. Guardar el modelo clasificador usando pickle
    # pickle.dump serializa objetos Python para guardarlos
    ruta_modelo = os.path.join(MODEL_PATH, "clasificador_mediapipe.pkl")
    with open(ruta_modelo, 'wb') as archivo:  # 'wb' = write binary
        pickle.dump(modelo, archivo)
    print(f"✓ Modelo guardado: {ruta_modelo}")
    
    # 2. Guardar nombres de clases en JSON
    # JSON es formato de texto legible
    ruta_clases = os.path.join(MODEL_PATH, "clases.json")
    with open(ruta_clases, 'w') as archivo:
        # json.dump serializa a JSON
        # indent=4 hace el JSON más legible con indentación
        json.dump(nombres_clases, archivo, indent=4)
    print(f"✓ Clases guardadas: {ruta_clases}")
    
    # 3. Guardar información del modelo
    info_modelo = {
        "precision": float(precision),
        "num_clases": len(nombres_clases),
        "embedding_dim": 1024,  # MobileNetV3 genera embeddings de 1024 dimensiones
        "modelo_mediapipe": MODEL_FILE,
        "clases": nombres_clases,
        "framework": "MediaPipe Image Embedder + Random Forest"
    }
    
    ruta_info = os.path.join(MODEL_PATH, "info_modelo.json")
    with open(ruta_info, 'w') as archivo:
        json.dump(info_modelo, archivo, indent=4)
    print(f"✓ Información guardada: {ruta_info}")
    
    # 4. Copiar el modelo de MediaPipe a la carpeta modelos
    # Esto facilita la distribución del proyecto completo
    import shutil
    destino_modelo_mp = os.path.join(MODEL_PATH, MODEL_FILE)
    if not os.path.exists(destino_modelo_mp):
        shutil.copy(MODEL_FILE, destino_modelo_mp)
        print(f"✓ Modelo MediaPipe copiado: {destino_modelo_mp}")

# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """
    Función principal que ejecuta todo el proceso de entrenamiento
    """
    
    print("\n🚀 Iniciando proceso de entrenamiento...")
    
    # PASO 0: Verificar que existe la carpeta dataset
    if not os.path.exists(DATASET_PATH):
        print(f"\n❌ Error: No se encontró la carpeta '{DATASET_PATH}'")
        print("   Asegúrate de que la carpeta existe y contiene las 10 subcarpetas")
        return
    
    # PASO 1: Descargar modelo de MediaPipe si es necesario
    try:
        descargar_modelo_mediapipe()
    except Exception as e:
        print(f"\n❌ No se pudo descargar el modelo de MediaPipe")
        return
    
    # PASO 2: Inicializar MediaPipe Image Embedder
    try:
        embedder = MediaPipeEmbedder(MODEL_FILE)
    except Exception as e:
        print(f"\n❌ Error al inicializar MediaPipe: {e}")
        return
    
    # PASO 3: Cargar dataset y extraer embeddings con MediaPipe
    X, y, nombres_clases = cargar_dataset_con_mediapipe(embedder)
    
    # Verificar que se cargaron datos
    if len(X) == 0:
        print("\n❌ Error: No se cargaron imágenes del dataset")
        return
    
    # PASO 4: Entrenar el modelo
    modelo, X_test, y_test = entrenar_modelo(X, y)
    
    # PASO 5: Evaluar el modelo
    precision = evaluar_modelo(modelo, X_test, y_test, nombres_clases)
    
    # PASO 6: Guardar el modelo
    guardar_modelo(modelo, nombres_clases, precision)
    
    print("\n" + "=" * 70)
    print("✅ PROCESO COMPLETADO EXITOSAMENTE")
    print("=" * 70)
    print("\n📋 Resumen:")
    print(f"  • Precisión alcanzada: {precision * 100:.2f}%")
    print(f"  • Número de clases: {len(nombres_clases)}")
    print(f"  • Total de imágenes: {len(X)}")
    print(f"  • Framework: MediaPipe Image Embedder + Random Forest")
    print("\n💡 Próximos pasos:")
    print("   1. Si la precisión es buena (>80%), continúa al siguiente script")
    print("   2. Si la precisión es baja, considera:")
    print("      - Agregar más imágenes variadas")
    print("      - Verificar calidad de las imágenes")
    print("      - Ajustar parámetros del Random Forest")
    print("   3. Ejecuta: python3 3_sistema_completo_mediapipe.py")
    print("\n")

# ============================================================================
# PUNTO DE ENTRADA DEL SCRIPT
# ============================================================================

if __name__ == "__main__":
    main()
