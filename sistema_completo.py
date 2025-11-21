"""
Sistema completo que integra:
1. Clasificación de elementos de laboratorio con MediaPipe Image Embedder
2. Detección y cálculo de velocidad de personas con OpenCV2
3. Procesamiento multihilo para mejor rendimiento

Este sistema usa tres hilos principales:
- Hilo 1: Captura de video desde la cámara web
- Hilo 2: Procesamiento (detección de personas y clasificación de elementos)
- Hilo 3: Visualización de resultados en pantalla
"""

import cv2
import numpy as np
import threading
import queue
import time
import pickle
import json
import os
import math
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ============================================================================
# CONFIGURACIÓN GLOBAL
# ============================================================================

# Rutas de modelos y archivos necesarios
MODEL_PATH = "modelos"
CLASIFICADOR_PATH = os.path.join(MODEL_PATH, "clasificador_mediapipe.pkl")
CLASES_PATH = os.path.join(MODEL_PATH, "clases.json")
MEDIAPIPE_MODEL = os.path.join(MODEL_PATH, "mobilenet_v3_small.tflite")

# Parámetros de calibración de cámara para detección de velocidad
PIXELS_POR_METRO = 50  # Ajustar según tu escena (calibrar midiendo objeto conocido)
UMBRAL_DISTANCIA = 100  # Distancia máxima en píxeles para tracking
VENTANA_SUAVIZADO = 10  # Número de mediciones para suavizar velocidad

# Tamaños de colas para comunicación entre hilos
# Colas más grandes = más buffering pero más latencia
TAMAÑO_COLA_CAPTURA = 5
TAMAÑO_COLA_PROCESAMIENTO = 5

# Bandera global para controlar ejecución de todos los hilos
# Cuando ejecutando = False, todos los hilos terminan
ejecutando = True

# ============================================================================
# CLASE: PERSONA RASTREADA
# ============================================================================

class PersonaRastreada:
    """
    Representa una persona siendo rastreada para calcular su velocidad
    Almacena posiciones históricas y calcula velocidad promedio
    """
    
    def __init__(self, id_persona, posicion_inicial):
        """
        Constructor de la clase PersonaRastreada
        
        Parámetros:
            id_persona: identificador único de esta persona
            posicion_inicial: tupla (x, y) con la posición inicial del centro
        """
        self.id = id_persona  # ID único para esta persona
        
        # deque es una cola de doble extremo con tamaño máximo
        # maxlen=VENTANA_SUAVIZADO hace que automáticamente elimine elementos antiguos
        # Esto mantiene solo las últimas N posiciones
        self.posiciones = deque(maxlen=VENTANA_SUAVIZADO)
        self.posiciones.append(posicion_inicial)
        
        # Cola para velocidades históricas (también con tamaño limitado)
        self.velocidades = deque(maxlen=VENTANA_SUAVIZADO)
        
        # time.time() devuelve timestamp actual en segundos desde epoch
        self.tiempo_ultimo_update = time.time()
        
        # Contador de frames donde no se detectó esta persona
        self.frames_sin_deteccion = 0
        
        # Color aleatorio para visualización de esta persona
        # np.random.randint genera enteros aleatorios en el rango [0, 255]
        self.color = (
            np.random.randint(0, 255),
            np.random.randint(0, 255),
            np.random.randint(0, 255)
        )
    
    def actualizar_posicion(self, nueva_posicion):
        """
        Actualiza la posición de la persona y calcula su velocidad
        
        La velocidad se calcula usando:
        velocidad = distancia / tiempo
        
        Parámetros:
            nueva_posicion: tupla (x, y) con la nueva posición
        """
        # Obtener tiempo actual
        tiempo_actual = time.time()
        
        # Calcular tiempo transcurrido desde última actualización
        delta_tiempo = tiempo_actual - self.tiempo_ultimo_update
        
        # Obtener última posición conocida
        # [-1] accede al último elemento de la cola
        posicion_anterior = self.posiciones[-1]
        
        # Calcular distancia euclidiana entre posiciones
        # Fórmula: d = sqrt((x2-x1)² + (y2-y1)²)
        # math.sqrt calcula la raíz cuadrada
        distancia_pixeles = math.sqrt(
            (nueva_posicion[0] - posicion_anterior[0])**2 + 
            (nueva_posicion[1] - posicion_anterior[1])**2
        )
        
        # Convertir distancia de píxeles a metros
        # División simple usando factor de calibración
        distancia_metros = distancia_pixeles / PIXELS_POR_METRO
        
        # Calcular velocidad en metros por segundo
        if delta_tiempo > 0:
            velocidad_ms = distancia_metros / delta_tiempo
        else:
            # Evitar división por cero
            velocidad_ms = 0
        
        # Convertir velocidad a kilómetros por hora
        # 1 m/s = 3.6 km/h (porque 1 km = 1000 m y 1 h = 3600 s)
        velocidad_kmh = velocidad_ms * 3.6
        
        # Agregar nueva velocidad a la cola
        # append agrega al final de la cola
        self.velocidades.append(velocidad_kmh)
        
        # Agregar nueva posición a la cola
        self.posiciones.append(nueva_posicion)
        
        # Actualizar timestamp
        self.tiempo_ultimo_update = tiempo_actual
        
        # Reiniciar contador de frames sin detección
        self.frames_sin_deteccion = 0
    
    def obtener_velocidad_promedio(self):
        """
        Calcula la velocidad promedio de las últimas mediciones
        Esto suaviza el cálculo y reduce ruido
        
        Retorna:
            float: velocidad promedio en km/h
        """
        if len(self.velocidades) == 0:
            return 0.0
        
        # np.mean calcula el promedio aritmético
        # list() convierte deque a lista para numpy
        return np.mean(list(self.velocidades))
    
    def obtener_posicion_actual(self):
        """
        Obtiene la posición más reciente
        
        Retorna:
            tupla (x, y) con la posición actual
        """
        return self.posiciones[-1]
    
    def marcar_no_detectada(self):
        """
        Incrementa el contador de frames sin detección
        Se llama cuando la persona no aparece en un frame
        """
        self.frames_sin_deteccion += 1

# ============================================================================
# CLASE: CLASIFICADOR CON MEDIAPIPE
# ============================================================================

class ClasificadorMediaPipe:
    """
    Clasificador de elementos de laboratorio usando MediaPipe Image Embedder
    
    Proceso:
    1. MediaPipe extrae embedding (vector de características) de la imagen
    2. El clasificador Random Forest predice la clase usando ese embedding
    """
    
    def __init__(self):
        """
        Constructor: carga el modelo de MediaPipe y el clasificador entrenado
        """
        print("📦 Cargando clasificador MediaPipe...")
        
        # Verificar que existen todos los archivos necesarios
        archivos_necesarios = [
            CLASIFICADOR_PATH,
            CLASES_PATH,
            MEDIAPIPE_MODEL
        ]
        
        for archivo in archivos_necesarios:
            if not os.path.exists(archivo):
                raise FileNotFoundError(
                    f"No se encontró: {archivo}\n"
                    "Ejecuta primero: python3 1_entrenar_clasificador_mediapipe.py"
                )
        
        # Cargar el clasificador Random Forest entrenado
        # pickle.load deserializa el objeto guardado
        with open(CLASIFICADOR_PATH, 'rb') as f:  # 'rb' = read binary
            self.modelo = pickle.load(f)
        
        # Cargar nombres de las clases
        with open(CLASES_PATH, 'r') as f:
            self.clases = json.load(f)
        
        print(f"✓ Clasificador cargado: {len(self.clases)} clases")
        
        # Inicializar MediaPipe Image Embedder
        # BaseOptions configura parámetros generales como ruta del modelo
        base_options = python.BaseOptions(model_asset_path=MEDIAPIPE_MODEL)
        
        # ImageEmbedderOptions configura opciones específicas de embeddings
        options = vision.ImageEmbedderOptions(
            base_options=base_options,
            quantize=False,      # No usar cuantización (más precisión)
            l2_normalize=True    # Normalizar embeddings con norma L2
        )
        
        # Crear el Image Embedder
        # Este objeto convierte imágenes en vectores de características
        self.embedder = vision.ImageEmbedder.create_from_options(options)
        
        print("✓ MediaPipe Image Embedder inicializado")
    
    def clasificar(self, imagen):
        """
        Clasifica una imagen usando MediaPipe + Random Forest
        
        Proceso:
        1. Convertir imagen OpenCV (BGR) a formato MediaPipe (RGB)
        2. Extraer embedding con MediaPipe
        3. Clasificar embedding con Random Forest
        4. Obtener clase y confianza
        
        Parámetros:
            imagen: imagen en formato BGR (de OpenCV)
        
        Retorna:
            tupla (nombre_clase, confianza)
        """
        try:
            # Convertir de BGR (OpenCV) a RGB (MediaPipe)
            # cv2.cvtColor realiza conversión entre espacios de color
            imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
            
            # Crear objeto mp.Image que MediaPipe puede procesar
            # image_format especifica el formato de la imagen
            # data es el array numpy con los datos de píxeles
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=imagen_rgb
            )
            
            # Extraer embedding usando MediaPipe
            # embed() procesa la imagen y devuelve características
            resultado = self.embedder.embed(mp_image)
            
            # Obtener el vector de embedding
            # embeddings es una lista, tomamos el primer elemento
            # embedding es el vector de características propiamente dicho
            embedding = np.array(resultado.embeddings[0].embedding)
            
            # Reshape para formato que espera el clasificador
            # reshape(1, -1) convierte [n] en [[n]] (matriz 2D de 1 fila)
            # El clasificador espera múltiples muestras, aunque sea solo una
            embedding = embedding.reshape(1, -1)
            
            # Predecir clase usando Random Forest
            # predict devuelve array con las clases predichas
            # [0] toma la primera (y única) predicción
            prediccion = self.modelo.predict(embedding)[0]
            
            # Obtener probabilidades de todas las clases
            # predict_proba devuelve matriz de probabilidades
            # [0] toma la primera (y única) fila
            probabilidades = self.modelo.predict_proba(embedding)[0]
            
            # Confianza es la probabilidad de la clase predicha
            confianza = probabilidades[prediccion]
            
            # Obtener nombre de la clase
            nombre_clase = self.clases[prediccion]
            
            return nombre_clase, confianza
            
        except Exception as e:
            # En caso de error, retornar valores por defecto
            print(f"⚠️  Error en clasificación: {e}")
            return "Error", 0.0
    
    def __del__(self):
        """
        Destructor: cierra el embedder de MediaPipe
        """
        if hasattr(self, 'embedder'):
            self.embedder.close()

# ============================================================================
# CLASE: DETECTOR DE PERSONAS CON OPENCV2
# ============================================================================

class DetectorPersonasOpenCV:
    """
    Detector de personas usando HOG (Histogram of Oriented Gradients) de OpenCV2
    
    HOG es un descriptor de características usado para detección de objetos
    Es especialmente efectivo para detectar personas
    """
    
    def __init__(self):
        """
        Constructor: inicializa el detector HOG de OpenCV
        """
        print("🚶 Inicializando detector de personas OpenCV2...")
        
        # cv2.HOGDescriptor crea un descriptor HOG
        # HOG detecta bordes y formas en diferentes orientaciones
        self.hog = cv2.HOGDescriptor()
        
        # Cargar el detector de personas pre-entrenado
        # Este modelo fue entrenado en el dataset INRIA Person
        # cv2.HOGDescriptor_getDefaultPeopleDetector() devuelve los coeficientes SVM
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        
        # Diccionario de personas rastreadas
        # key: ID de persona, value: objeto PersonaRastreada
        self.personas_rastreadas = {}
        
        # Contador para IDs únicos
        self.siguiente_id = 0
        
        # Máximo de frames sin detección antes de eliminar persona
        self.max_frames_sin_deteccion = 30
        
        print("✓ Detector de personas OpenCV2 listo")
    
    def detectar(self, frame):
        """
        Detecta personas en un frame usando HOG de OpenCV2
        
        Parámetros:
            frame: imagen en formato BGR
        
        Retorna:
            lista de rectángulos (x, y, w, h) donde se detectaron personas
        """
        # detectMultiScale busca objetos en múltiples escalas
        # Parámetros:
        #   - frame: imagen a procesar
        #   - winStride: paso de la ventana deslizante (menor = más preciso pero lento)
        #   - padding: padding alrededor de la ventana
        #   - scale: factor de escala entre niveles de pirámide de imágenes
        rectangulos, pesos = self.hog.detectMultiScale(
            frame,
            winStride=(8, 8),    # Ventana se mueve de 8 en 8 píxeles
            padding=(4, 4),      # Padding de 4 píxeles
            scale=1.05           # Cada nivel es 5% más grande que el anterior
        )
        
        # Convertir a lista
        # Si no hay detecciones, rectangulos es un array vacío
        return list(rectangulos) if len(rectangulos) > 0 else []
    
    def calcular_centro(self, rectangulo):
        """
        Calcula el centro de un rectángulo
        
        Parámetros:
            rectangulo: tupla (x, y, w, h)
                x, y: esquina superior izquierda
                w: ancho
                h: alto
        
        Retorna:
            tupla (cx, cy) con coordenadas del centro
        """
        x, y, w, h = rectangulo
        # Centro en x: esquina izquierda + mitad del ancho
        # Centro en y: esquina superior + mitad del alto
        # // es división entera (sin decimales)
        cx = x + w // 2
        cy = y + h // 2
        return (cx, cy)
    
    def actualizar_tracking(self, rectangulos):
        """
        Actualiza el tracking de personas detectadas
        
        Este método asocia las detecciones actuales con personas ya rastreadas
        usando la distancia entre posiciones
        
        Parámetros:
            rectangulos: lista de rectángulos detectados en este frame
        """
        # Calcular centros de todas las detecciones actuales
        centros = [self.calcular_centro(rect) for rect in rectangulos]
        
        # Marcar todas las personas rastreadas como no detectadas en este frame
        # Más adelante se marcarán como detectadas las que se encuentren
        for persona in self.personas_rastreadas.values():
            persona.marcar_no_detectada()
        
        # Lista para saber qué detecciones ya fueron asignadas
        # Inicialmente todas son False (no asignadas)
        asignadas = [False] * len(centros)
        
        # Para cada persona que ya estamos rastreando
        # list() crea una copia de las keys para poder modificar el dict en el loop
        for id_p, persona in list(self.personas_rastreadas.items()):
            
            # Obtener última posición conocida de esta persona
            pos_ant = persona.obtener_posicion_actual()
            
            # Buscar la detección actual más cercana a esta posición
            mejor_dist = float('inf')  # Inicializar con infinito
            mejor_idx = -1  # Índice de la mejor detección
            
            # Revisar cada detección actual
            for i, centro in enumerate(centros):
                # Si esta detección ya fue asignada, saltarla
                if asignadas[i]:
                    continue
                
                # Calcular distancia euclidiana
                dist = math.sqrt(
                    (centro[0] - pos_ant[0])**2 + 
                    (centro[1] - pos_ant[1])**2
                )
                
                # Si esta detección está más cerca y dentro del umbral
                if dist < mejor_dist and dist < UMBRAL_DISTANCIA:
                    mejor_dist = dist
                    mejor_idx = i
            
            # Si encontramos una detección cercana
            if mejor_idx != -1:
                # Actualizar posición de la persona
                persona.actualizar_posicion(centros[mejor_idx])
                # Marcar detección como asignada
                asignadas[mejor_idx] = True
        
        # Crear nuevas personas para detecciones no asignadas
        for i, centro in enumerate(centros):
            if not asignadas[i]:
                # Crear nueva instancia de PersonaRastreada
                nueva = PersonaRastreada(self.siguiente_id, centro)
                # Agregar al diccionario
                self.personas_rastreadas[self.siguiente_id] = nueva
                # Incrementar contador de IDs
                self.siguiente_id += 1
        
        # Eliminar personas que llevan mucho tiempo sin ser detectadas
        ids_eliminar = []
        for id_p, persona in self.personas_rastreadas.items():
            if persona.frames_sin_deteccion > self.max_frames_sin_deteccion:
                ids_eliminar.append(id_p)
        
        # Eliminar del diccionario
        for id_p in ids_eliminar:
            del self.personas_rastreadas[id_p]

# ============================================================================
# CLASE: PROCESADOR PRINCIPAL
# ============================================================================

class ProcesadorPrincipal:
    """
    Clase que integra:
    - Clasificación de elementos con MediaPipe
    - Detección de personas y velocidad con OpenCV2
    
    Permite cambiar entre modos en tiempo real
    """
    
    def __init__(self):
        """
        Constructor: inicializa clasificador y detector
        """
        print("\n" + "=" * 70)
        print("INICIALIZANDO SISTEMA COMPLETO")
        print("=" * 70)
        
        # Inicializar clasificador de elementos con MediaPipe
        self.clasificador = ClasificadorMediaPipe()
        
        # Inicializar detector de personas con OpenCV2
        self.detector_personas = DetectorPersonasOpenCV()
        
        # Estado del modo de detección
        # True: detectar elementos, False: detectar personas
        self.modo_elementos = True
        
        print("\n✓ Sistema completo inicializado")
        print("=" * 70)
    
    def procesar_frame(self, frame):
        """
        Procesa un frame según el modo activo
        
        Parámetros:
            frame: imagen a procesar (BGR)
        
        Retorna:
            frame procesado con anotaciones
        """
        # Crear copia del frame para no modificar el original
        frame_procesado = frame.copy()
        
        # MODO 1: Clasificación de elementos con MediaPipe
        if self.modo_elementos:
            try:
                # Clasificar el frame usando MediaPipe
                nombre_clase, confianza = self.clasificador.clasificar(frame)
                
                # Preparar texto a mostrar
                texto = f"{nombre_clase}: {confianza*100:.1f}%"
                
                # Determinar color según nivel de confianza
                if confianza > 0.7:
                    color = (0, 255, 0)      # Verde: alta confianza
                elif confianza > 0.4:
                    color = (0, 255, 255)    # Amarillo: confianza media
                else:
                    color = (0, 0, 255)      # Rojo: baja confianza
                
                # Dibujar caja de fondo para el texto
                # cv2.rectangle dibuja un rectángulo
                # -1 significa relleno completo
                cv2.rectangle(frame_procesado, (10, 10), (750, 90), 
                            (0, 0, 0), -1)
                
                # Dibujar modo actual
                cv2.putText(frame_procesado, "MODO: Clasificacion con MediaPipe", 
                          (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                          0.7, (255, 255, 255), 2)
                
                # Dibujar resultado de clasificación
                cv2.putText(frame_procesado, texto, 
                          (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 
                          0.9, color, 2)
                
            except Exception as e:
                # Mostrar error si algo falla
                cv2.putText(frame_procesado, f"Error: {str(e)}", 
                          (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                          0.7, (0, 0, 255), 2)
        
        # MODO 2: Detección de personas y velocidad con OpenCV2
        else:
            # Detectar personas usando HOG de OpenCV2
            rectangulos = self.detector_personas.detectar(frame)
            
            # Actualizar tracking de personas
            self.detector_personas.actualizar_tracking(rectangulos)
            
            # Dibujar cada detección
            for rect in rectangulos:
                x, y, w, h = rect
                centro = self.detector_personas.calcular_centro(rect)
                
                # Buscar persona rastreada correspondiente
                persona_encontrada = None
                for persona in self.detector_personas.personas_rastreadas.values():
                    pos = persona.obtener_posicion_actual()
                    # Calcular distancia al centro de esta detección
                    dist = math.sqrt(
                        (centro[0] - pos[0])**2 + 
                        (centro[1] - pos[1])**2
                    )
                    # Si está muy cerca, es la misma persona
                    if dist < 50:
                        persona_encontrada = persona
                        break
                
                if persona_encontrada:
                    # Obtener velocidad promedio
                    velocidad = persona_encontrada.obtener_velocidad_promedio()
                    
                    # Dibujar caja alrededor de la persona
                    cv2.rectangle(frame_procesado, (x, y), (x+w, y+h), 
                                persona_encontrada.color, 3)
                    
                    # Dibujar ID
                    cv2.putText(frame_procesado, f"ID: {persona_encontrada.id}", 
                              (x, y-35), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, persona_encontrada.color, 2)
                    
                    # Preparar texto de velocidad
                    texto_vel = f"{velocidad:.1f} KM/H"
                    
                    # Calcular tamaño del texto para hacer fondo
                    (ancho_texto, alto_texto), _ = cv2.getTextSize(
                        texto_vel, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
                    )
                    
                    # Dibujar fondo negro para el texto
                    cv2.rectangle(frame_procesado, 
                                (x-2, y-12), 
                                (x + ancho_texto + 10, y - alto_texto - 15), 
                                (0, 0, 0), -1)
                    
                    # Dibujar texto de velocidad
                    cv2.putText(frame_procesado, texto_vel, 
                              (x+2, y-18), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.9, (0, 0, 255), 2)
                    
                    # Dibujar trayectoria (línea entre posiciones recientes)
                    if len(persona_encontrada.posiciones) > 1:
                        puntos = list(persona_encontrada.posiciones)
                        for i in range(len(puntos) - 1):
                            # Dibujar línea entre posiciones consecutivas
                            cv2.line(frame_procesado, puntos[i], puntos[i+1], 
                                   (255, 255, 0), 2)
            
            # Mostrar información del modo
            num_personas = len(self.detector_personas.personas_rastreadas)
            cv2.rectangle(frame_procesado, (10, 10), (500, 90), 
                        (0, 0, 0), -1)
            cv2.putText(frame_procesado, "MODO: Deteccion con OpenCV2", 
                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            cv2.putText(frame_procesado, f"Personas detectadas: {num_personas}", 
                       (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)
        
        return frame_procesado

# ============================================================================
# HILO 1: CAPTURA DE VIDEO
# ============================================================================

def hilo_captura(cola_frames, id_camara=0):
    """
    Hilo dedicado a capturar frames de la cámara web
    Se ejecuta continuamente colocando frames en una cola
    
    Parámetros:
        cola_frames: queue.Queue donde se colocan frames capturados
        id_camara: ID de la cámara (0 = cámara por defecto)
    """
    global ejecutando
    
    print(f"\n📹 [HILO CAPTURA] Iniciando captura desde cámara {id_camara}...")
    
    # Abrir cámara
    # cv2.VideoCapture crea un objeto para capturar video
    # 0 es la cámara por defecto, 1 sería la segunda cámara, etc.
    camara = cv2.VideoCapture(id_camara)
    
    # Verificar que la cámara se abrió correctamente
    if not camara.isOpened():
        print("❌ [HILO CAPTURA] Error: No se pudo abrir la cámara")
        ejecutando = False
        return
    
    print("✓ [HILO CAPTURA] Cámara abierta correctamente")
    
    # Configurar propiedades de la cámara (opcional)
    # CAP_PROP_FRAME_WIDTH y CAP_PROP_FRAME_HEIGHT ajustan resolución
    # CAP_PROP_FPS ajusta frames por segundo
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camara.set(cv2.CAP_PROP_FPS, 30)
    
    contador_frames = 0
    
    # Loop principal de captura
    while ejecutando:
        # Capturar frame
        # read() devuelve (ret, frame)
        # ret: True si se capturó correctamente
        # frame: imagen capturada
        ret, frame = camara.read()
        
        if not ret:
            print("⚠️ [HILO CAPTURA] Error al capturar frame")
            time.sleep(0.1)
            continue
        
        try:
            # Intentar colocar frame en la cola
            # put con timeout evita bloqueo indefinido
            # Si la cola está llena, espera máximo 0.1 segundos
            cola_frames.put(frame, timeout=0.1)
            contador_frames += 1
            
            # Cada 100 frames, mostrar estadística
            if contador_frames % 100 == 0:
                print(f"📹 [HILO CAPTURA] Frames capturados: {contador_frames}")
                
        except queue.Full:
            # Si la cola está llena, eliminar frame antiguo y agregar nuevo
            try:
                cola_frames.get_nowait()  # Eliminar sin esperar
                cola_frames.put(frame, timeout=0.1)
            except:
                pass
    
    # Liberar cámara al terminar
    camara.release()
    print("✓ [HILO CAPTURA] Cámara liberada")

# ============================================================================
# HILO 2: PROCESAMIENTO
# ============================================================================

def hilo_procesamiento(cola_entrada, cola_salida, procesador):
    """
    Hilo dedicado a procesar frames: clasificar o detectar según modo activo
    
    Parámetros:
        cola_entrada: queue.Queue de donde toma frames sin procesar
        cola_salida: queue.Queue donde coloca frames procesados
        procesador: instancia de ProcesadorPrincipal
    """
    global ejecutando
    
    print("\n⚙️ [HILO PROCESAMIENTO] Iniciando procesamiento...")
    
    contador_procesados = 0
    tiempo_inicio = time.time()
    
    # Loop principal de procesamiento
    while ejecutando:
        try:
            # Obtener frame de la cola de entrada
            # get con timeout evita bloqueo indefinido
            frame = cola_entrada.get(timeout=0.1)
            
            # Procesar el frame usando el procesador principal
            # Esto aplica clasificación o detección según el modo activo
            frame_procesado = procesador.procesar_frame(frame)
            
            # Colocar frame procesado en cola de salida
            try:
                cola_salida.put(frame_procesado, timeout=0.1)
                contador_procesados += 1
                
                # Cada 100 frames, mostrar estadísticas
                if contador_procesados % 100 == 0:
                    tiempo_transcurrido = time.time() - tiempo_inicio
                    fps = 100 / tiempo_transcurrido if tiempo_transcurrido > 0 else 0
                    print(f"⚙️ [HILO PROCESAMIENTO] Procesados: {contador_procesados} "
                          f"({fps:.1f} FPS)")
                    tiempo_inicio = time.time()
                    
            except queue.Full:
                # Si cola de salida está llena, descartar frame antiguo
                try:
                    cola_salida.get_nowait()
                    cola_salida.put(frame_procesado, timeout=0.1)
                except:
                    pass
                    
        except queue.Empty:
            # Si no hay frames disponibles, esperar un poco
            time.sleep(0.01)
            continue
    
    print("✓ [HILO PROCESAMIENTO] Procesamiento finalizado")

# ============================================================================
# HILO 3: VISUALIZACIÓN
# ============================================================================

def hilo_visualizacion(cola_frames_procesados, procesador):
    """
    Hilo dedicado a mostrar frames procesados en pantalla
    También maneja la interacción con el usuario (teclas)
    
    Parámetros:
        cola_frames_procesados: queue.Queue de frames procesados
        procesador: instancia de ProcesadorPrincipal para cambiar modos
    """
    global ejecutando
    
    print("\n🖥️ [HILO VISUALIZACIÓN] Iniciando visualización...")
    
    # Nombre de la ventana
    # Este texto aparecerá en la barra de título
    nombre_ventana = "Sistema MediaPipe + OpenCV2 - [E]lementos [P]ersonas [Q]uit"
    
    # Crear ventana
    # WINDOW_NORMAL permite redimensionar la ventana
    cv2.namedWindow(nombre_ventana, cv2.WINDOW_NORMAL)
    
    contador_mostrados = 0
    tiempo_inicio = time.time()
    ultimo_fps = 0
    
    # Loop de visualización
    while ejecutando:
        try:
            # Obtener frame procesado de la cola
            frame = cola_frames_procesados.get(timeout=0.1)
            
            contador_mostrados += 1
            
            # Calcular FPS de visualización cada 30 frames
            if contador_mostrados % 30 == 0:
                tiempo_transcurrido = time.time() - tiempo_inicio
                ultimo_fps = 30 / tiempo_transcurrido if tiempo_transcurrido > 0 else 0
                tiempo_inicio = time.time()
            
            # Agregar FPS al frame
            # Posición en esquina superior derecha
            cv2.putText(frame, f"FPS: {ultimo_fps:.1f}", 
                       (frame.shape[1] - 150, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            
            # Agregar instrucciones en la parte inferior
            texto_instrucciones = "Teclas: [E]=Elementos [P]=Personas [S]=Captura [Q]=Salir"
            cv2.putText(frame, texto_instrucciones, 
                       (10, frame.shape[0] - 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 255), 1)
            
            # Mostrar frame en la ventana
            # imshow actualiza la ventana con la nueva imagen
            cv2.imshow(nombre_ventana, frame)
            
            # Procesar teclas presionadas
            # waitKey espera 1 milisegundo por una tecla
            # & 0xFF extrae los últimos 8 bits (para compatibilidad)
            tecla = cv2.waitKey(1) & 0xFF
            
            # Tecla Q o q: Salir
            if tecla == ord('q') or tecla == ord('Q'):
                print("\n👋 [HILO VISUALIZACIÓN] Usuario solicitó salir")
                ejecutando = False
                break
            
            # Tecla E o e: Modo Elementos
            elif tecla == ord('e') or tecla == ord('E'):
                procesador.modo_elementos = True
                print("\n🔄 Modo cambiado: CLASIFICACIÓN DE ELEMENTOS (MediaPipe)")
            
            # Tecla P o p: Modo Personas
            elif tecla == ord('p') or tecla == ord('P'):
                procesador.modo_elementos = False
                print("\n🔄 Modo cambiado: DETECCIÓN DE PERSONAS (OpenCV2)")
            
            # Tecla S o s: Guardar captura
            elif tecla == ord('s') or tecla == ord('S'):
                # Generar nombre único con timestamp
                timestamp = int(time.time())
                modo = "elementos" if procesador.modo_elementos else "personas"
                nombre_archivo = f"captura_{modo}_{timestamp}.jpg"
                
                # Guardar imagen
                cv2.imwrite(nombre_archivo, frame)
                print(f"\n📸 Captura guardada: {nombre_archivo}")
            
            # Tecla C o c: Mostrar calibración
            elif tecla == ord('c') or tecla == ord('C'):
                print("\n📏 INSTRUCCIONES DE CALIBRACIÓN:")
                print("   1. Coloca un objeto de tamaño conocido en la escena")
                print("      (ejemplo: una regla de 1 metro)")
                print("   2. Mide cuántos píxeles ocupa en la imagen")
                print("   3. Calcula: PIXELS_POR_METRO = píxeles / metros")
                print("   4. Actualiza la variable en el script")
                print(f"   5. Valor actual: {PIXELS_POR_METRO} píxeles/metro")
                
        except queue.Empty:
            # Si no hay frames disponibles, esperar
            time.sleep(0.01)
            continue
    
    # Cerrar ventanas al terminar
    # destroyAllWindows cierra todas las ventanas de OpenCV
    cv2.destroyAllWindows()
    print("✓ [HILO VISUALIZACIÓN] Ventanas cerradas")

# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """
    Función principal que coordina todos los hilos del sistema
    
    Flujo:
    1. Verifica archivos necesarios
    2. Inicializa el procesador (MediaPipe + OpenCV2)
    3. Crea colas de comunicación entre hilos
    4. Inicia los 3 hilos
    5. Espera a que el usuario termine
    6. Limpia recursos
    """
    global ejecutando
    
    print("\n" + "=" * 70)
    print("SISTEMA COMPLETO: MediaPipe + OpenCV2 + MULTITHREADING")
    print("=" * 70)
    print("\n📋 Componentes del sistema:")
    print("  ✓ MediaPipe Image Embedder: Clasificación de elementos")
    print("  ✓ OpenCV2 HOG Descriptor: Detección de personas")
    print("  ✓ Threading: Procesamiento en paralelo")
    print("  ✓ Tracking: Cálculo de velocidad en tiempo real")
    print("=" * 70)
    
    try:
        # Verificar que el modelo fue entrenado
        if not os.path.exists(CLASIFICADOR_PATH):
            raise FileNotFoundError(
                f"\n❌ No se encontró el modelo entrenado.\n\n"
                f"   Archivo faltante: {CLASIFICADOR_PATH}\n\n"
                f"   SOLUCIÓN:\n"
                f"   1. Ejecuta primero el script de entrenamiento:\n"
                f"      python3 1_entrenar_clasificador_mediapipe.py\n"
                f"   2. Espera a que termine completamente\n"
                f"   3. Verifica que se creó la carpeta 'modelos/'\n"
                f"   4. Luego ejecuta este script nuevamente\n"
            )
        
        # Inicializar procesador principal
        # Esto carga el clasificador de MediaPipe y el detector de OpenCV2
        procesador = ProcesadorPrincipal()
        
        # Crear colas para comunicación entre hilos
        # Queue es thread-safe (seguro para usar entre hilos)
        # maxsize limita el tamaño para evitar uso excesivo de memoria
        cola_captura = queue.Queue(maxsize=TAMAÑO_COLA_CAPTURA)
        cola_procesamiento = queue.Queue(maxsize=TAMAÑO_COLA_PROCESAMIENTO)
        
        print("\n🚀 Iniciando hilos del sistema...")
        print("-" * 70)
        
        # Crear los 3 hilos
        # threading.Thread crea un nuevo hilo de ejecución
        # Parámetros:
        #   - target: función que ejecutará el hilo
        #   - args: tupla con argumentos para la función
        #   - daemon: si True, el hilo termina cuando el programa principal termina
        
        # HILO 1: Captura de video
        # daemon=True porque si el programa termina, no necesitamos seguir capturando
        thread_captura = threading.Thread(
            target=hilo_captura,
            args=(cola_captura,),
            daemon=True,
            name="HiloCaptura"
        )
        
        # HILO 2: Procesamiento
        # daemon=True porque el procesamiento debe detenerse con el programa
        thread_procesamiento = threading.Thread(
            target=hilo_procesamiento,
            args=(cola_captura, cola_procesamiento, procesador),
            daemon=True,
            name="HiloProcesamiento"
        )
        
        # HILO 3: Visualización
        # daemon=False porque es el hilo de interacción principal
        # Este hilo maneja las teclas del usuario
        thread_visualizacion = threading.Thread(
            target=hilo_visualizacion,
            args=(cola_procesamiento, procesador),
            daemon=False,
            name="HiloVisualizacion"
        )
        
        # Iniciar hilos en orden
        # start() comienza la ejecución del hilo
        
        print("▶️  Iniciando hilo de captura...")
        thread_captura.start()
        time.sleep(0.5)  # Pausa para que la cámara se inicialice
        
        print("▶️  Iniciando hilo de procesamiento...")
        thread_procesamiento.start()
        time.sleep(0.5)
        
        print("▶️  Iniciando hilo de visualización...")
        thread_visualizacion.start()
        
        print("\n✓ Todos los hilos iniciados correctamente")
        print("-" * 70)
        print("\n💡 CONTROLES:")
        print("  • Tecla [E]: Modo Clasificación de Elementos (MediaPipe)")
        print("  • Tecla [P]: Modo Detección de Personas (OpenCV2)")
        print("  • Tecla [S]: Guardar captura de pantalla")
        print("  • Tecla [C]: Mostrar info de calibración")
        print("  • Tecla [Q]: Salir del programa")
        print("-" * 70)
        print("\n🎬 Sistema en ejecución...")
        print("   Presiona las teclas en la ventana de video (no en terminal)\n")
        
        # Esperar a que el hilo de visualización termine
        # join() bloquea hasta que el hilo termine
        # El hilo de visualización termina cuando el usuario presiona 'Q'
        thread_visualizacion.join()
        
        # Cuando llegamos aquí, el usuario presionó 'Q'
        # ejecutando ya es False, así que los hilos daemon terminarán
        
        print("\n" + "=" * 70)
        print("✅ SISTEMA FINALIZADO CORRECTAMENTE")
        print("=" * 70)
        print("\n📊 Estadísticas finales:")
        print(f"  • Hilos activos: {threading.active_count()}")
        print("\n¡Gracias por usar el sistema!")
        
    except FileNotFoundError as e:
        # Error: falta el modelo entrenado
        print(str(e))
        ejecutando = False
        
    except KeyboardInterrupt:
        # Usuario presionó Ctrl+C en la terminal
        print("\n\n⚠️  Interrupción por teclado (Ctrl+C)")
        print("   Deteniendo sistema...")
        ejecutando = False
        
    except Exception as e:
        # Cualquier otro error inesperado
        print(f"\n❌ Error inesperado: {e}")
        print("\n📋 Información de depuración:")
        import traceback
        traceback.print_exc()
        ejecutando = False
    
    finally:
        # Este bloque SIEMPRE se ejecuta, haya o no errores
        # Asegura que los recursos se liberen correctamente
        
        ejecutando = False
        print("\n🧹 Limpiando recursos...")
        
        # Dar tiempo a los hilos daemon para terminar
        time.sleep(1)
        
        # Cerrar cualquier ventana de OpenCV que quede abierta
        cv2.destroyAllWindows()
        
        print("✓ Recursos liberados")
        print("\n👋 Hasta pronto!\n")

# ============================================================================
# PUNTO DE ENTRADA DEL SCRIPT
# ============================================================================

# Este bloque solo se ejecuta si el script se ejecuta directamente
# No se ejecuta si el script se importa como módulo
if __name__ == "__main__":
    main()
