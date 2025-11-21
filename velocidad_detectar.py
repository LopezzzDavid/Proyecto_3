"""
Script MEJORADO para detectar personas y calcular su velocidad en tiempo real

MEJORAS IMPLEMENTADAS:
1. YOLO v8 (ultralytics) - Detección muy precisa de personas
2. MediaPipe Pose - Detecta pose humana incluso con oclusiones parciales
3. Filtro de Kalman - Suaviza tracking y reduce ruido
4. Calibración en tiempo real - Medir PIXELS_POR_METRO fácilmente
5. Múltiples detectores - Mayor robustez

REQUISITOS ADICIONALES:
pip3 install ultralytics mediapipe filterpy
"""

import cv2
import numpy as np
import time
from collections import deque
import math
import mediapipe as mp

# Intentar importar YOLO
try:
    from ultralytics import YOLO
    YOLO_DISPONIBLE = True
except ImportError:
    YOLO_DISPONIBLE = False
    print("⚠️  YOLO no disponible. Instala con: pip3 install ultralytics")

# Intentar importar Filtro de Kalman
try:
    from filterpy.kalman import KalmanFilter
    KALMAN_DISPONIBLE = True
except ImportError:
    KALMAN_DISPONIBLE = False
    print("⚠️  Filtro de Kalman no disponible. Instala con: pip3 install filterpy")

# ============================================================================
# CONFIGURACIÓN MEJORADA
# ============================================================================

# Parámetros de calibración
PIXELS_POR_METRO = 50  # Se puede calibrar en tiempo real con la tecla 'M'
DISTANCIA_REFERENCIA_METROS = 1.0  # Distancia para calibración

# Parámetros de tracking mejorados
UMBRAL_DISTANCIA = 150  # Aumentado para mejor tracking
VENTANA_SUAVIZADO = 15  # Más muestras para mejor promedio
CONFIANZA_MINIMA = 0.5  # Confianza mínima para YOLO

# Parámetros del Filtro de Kalman
INCERTIDUMBRE_PROCESO = 0.1  # Qué tanto puede cambiar la velocidad
INCERTIDUMBRE_MEDICION = 10.0  # Qué tan precisas son nuestras mediciones

# Colores mejorados
COLOR_PERSONA_PRINCIPAL = (0, 255, 0)
COLOR_PERSONA_SECUNDARIA = (255, 165, 0)
COLOR_VELOCIDAD = (0, 0, 255)
COLOR_TRAYECTORIA = (255, 255, 0)
COLOR_POSE = (255, 0, 255)

# ============================================================================
# CLASE: FILTRO DE KALMAN PARA TRACKING
# ============================================================================

class FiltroKalmanPersona:
    """
    Filtro de Kalman para suavizar el tracking de posición y velocidad
    
    El Filtro de Kalman es un algoritmo que:
    - Predice la siguiente posición basándose en el movimiento anterior
    - Corrige la predicción con la medición real
    - Reduce el ruido y hace el tracking más suave
    """
    
    def __init__(self):
        """
        Inicializa el Filtro de Kalman con 4 estados:
        - x: posición en X
        - y: posición en Y  
        - vx: velocidad en X
        - vy: velocidad en Y
        """
        if not KALMAN_DISPONIBLE:
            self.kalman = None
            return
        
        # Crear filtro con 4 dimensiones de estado y 2 de medición
        # dim_x=4: [x, y, vx, vy]
        # dim_z=2: [x, y] (solo medimos posición, no velocidad directamente)
        self.kalman = KalmanFilter(dim_x=4, dim_z=2)
        
        # Matriz de transición de estado (cómo evoluciona el sistema)
        # x_nuevo = x_anterior + vx * dt
        # y_nuevo = y_anterior + vy * dt
        # vx_nuevo = vx_anterior
        # vy_nuevo = vy_anterior
        dt = 1.0  # Asumimos 1 frame = 1 unidad de tiempo
        self.kalman.F = np.array([
            [1, 0, dt, 0],   # x = x + vx*dt
            [0, 1, 0, dt],   # y = y + vy*dt
            [0, 0, 1, 0],    # vx = vx
            [0, 0, 0, 1]     # vy = vy
        ])
        
        # Matriz de medición (qué observamos)
        # Solo medimos posición (x, y), no velocidad
        self.kalman.H = np.array([
            [1, 0, 0, 0],    # Medimos x
            [0, 1, 0, 0]     # Medimos y
        ])
        
        # Covarianza del ruido del proceso
        # Qué tanto puede cambiar el estado entre mediciones
        self.kalman.Q *= INCERTIDUMBRE_PROCESO
        
        # Covarianza del ruido de medición
        # Qué tan precisas son nuestras mediciones
        self.kalman.R *= INCERTIDUMBRE_MEDICION
        
        # Covarianza inicial (incertidumbre inicial del estado)
        self.kalman.P *= 1000
    
    def predecir(self):
        """
        Predice el siguiente estado basándose en el modelo
        
        Retorna:
            array [x, y] con la posición predicha
        """
        if self.kalman is None:
            return None
        
        # predict() calcula el siguiente estado sin medición
        self.kalman.predict()
        
        # Retornar solo posición (x, y)
        return self.kalman.x[:2]
    
    def actualizar(self, medicion):
        """
        Actualiza el filtro con una nueva medición
        
        Parámetros:
            medicion: array [x, y] con la posición medida
        """
        if self.kalman is None:
            return
        
        # update() corrige la predicción con la medición real
        self.kalman.update(medicion)
    
    def obtener_velocidad(self):
        """
        Obtiene la velocidad estimada por el filtro
        
        Retorna:
            float: velocidad en píxeles/frame
        """
        if self.kalman is None:
            return 0.0
        
        # Velocidad es la magnitud del vector [vx, vy]
        vx, vy = self.kalman.x[2], self.kalman.x[3]
        return math.sqrt(vx**2 + vy**2)
    
    def inicializar(self, posicion_inicial):
        """
        Inicializa el filtro con una posición inicial
        
        Parámetros:
            posicion_inicial: array [x, y]
        """
        if self.kalman is None:
            return
        
        # Estado inicial: [x, y, 0, 0] (velocidad inicial = 0)
        self.kalman.x = np.array([
            posicion_inicial[0],
            posicion_inicial[1],
            0.0,
            0.0
        ])

# ============================================================================
# CLASE: PERSONA RASTREADA MEJORADA
# ============================================================================

class PersonaRastreadaMejorada:
    """
    Versión mejorada con múltiples métodos de detección y Filtro de Kalman
    """
    
    def __init__(self, id_persona, posicion_inicial, bbox=None):
        """
        Constructor
        
        Parámetros:
            id_persona: ID único
            posicion_inicial: tupla (x, y)
            bbox: bounding box inicial [x, y, w, h]
        """
        self.id = id_persona
        self.posiciones = deque(maxlen=VENTANA_SUAVIZADO)
        self.posiciones.append(posicion_inicial)
        self.velocidades = deque(maxlen=VENTANA_SUAVIZADO)
        self.tiempo_ultimo_update = time.time()
        self.frames_sin_deteccion = 0
        self.color = (
            np.random.randint(50, 255),
            np.random.randint(50, 255),
            np.random.randint(50, 255)
        )
        
        # Bounding box actual
        self.bbox = bbox
        
        # Filtro de Kalman para tracking suave
        self.filtro_kalman = FiltroKalmanPersona()
        self.filtro_kalman.inicializar(np.array(posicion_inicial))
        
        # Confianza de detección (de YOLO)
        self.confianza = 1.0
        
        # Método de detección usado
        self.metodo_deteccion = "YOLO"
    
    def actualizar_posicion(self, nueva_posicion, bbox=None, confianza=1.0, metodo="YOLO"):
        """
        Actualiza posición con Filtro de Kalman para mayor suavidad
        
        Parámetros:
            nueva_posicion: tupla (x, y)
            bbox: bounding box [x, y, w, h]
            confianza: nivel de confianza (0-1)
            metodo: método de detección usado
        """
        # Actualizar Filtro de Kalman con la medición
        if self.filtro_kalman.kalman is not None:
            self.filtro_kalman.actualizar(np.array(nueva_posicion))
            # Usar posición filtrada (más suave)
            posicion_filtrada = tuple(self.filtro_kalman.kalman.x[:2].astype(int))
        else:
            posicion_filtrada = nueva_posicion
        
        # Calcular tiempo transcurrido
        tiempo_actual = time.time()
        delta_tiempo = tiempo_actual - self.tiempo_ultimo_update
        
        # Calcular distancia
        posicion_anterior = self.posiciones[-1]
        distancia_pixeles = math.sqrt(
            (posicion_filtrada[0] - posicion_anterior[0])**2 + 
            (posicion_filtrada[1] - posicion_anterior[1])**2
        )
        
        # Calcular velocidad
        distancia_metros = distancia_pixeles / PIXELS_POR_METRO
        
        if delta_tiempo > 0:
            velocidad_ms = distancia_metros / delta_tiempo
            velocidad_kmh = velocidad_ms * 3.6
            
            # Filtrar velocidades irreales (>50 km/h)
            if velocidad_kmh < 50:
                self.velocidades.append(velocidad_kmh)
        
        # Actualizar estado
        self.posiciones.append(posicion_filtrada)
        self.bbox = bbox
        self.confianza = confianza
        self.metodo_deteccion = metodo
        self.tiempo_ultimo_update = tiempo_actual
        self.frames_sin_deteccion = 0
    
    def predecir_posicion(self):
        """
        Predice la siguiente posición usando Filtro de Kalman
        
        Retorna:
            tupla (x, y) con posición predicha
        """
        if self.filtro_kalman.kalman is not None:
            pred = self.filtro_kalman.predecir()
            if pred is not None:
                return tuple(pred.astype(int))
        
        return self.obtener_posicion_actual()
    
    def obtener_velocidad_promedio(self):
        """Velocidad promedio suavizada"""
        if len(self.velocidades) == 0:
            return 0.0
        
        # Usar mediana en lugar de media para mayor robustez
        return float(np.median(list(self.velocidades)))
    
    def obtener_posicion_actual(self):
        """Posición más reciente"""
        return self.posiciones[-1]
    
    def marcar_no_detectada(self):
        """Incrementa contador de frames sin detección"""
        self.frames_sin_deteccion += 1
        
        # Predecir posición cuando no se detecta
        if self.filtro_kalman.kalman is not None:
            self.filtro_kalman.predecir()

# ============================================================================
# CLASE: DETECTOR MEJORADO CON MÚLTIPLES MÉTODOS
# ============================================================================

class DetectorVelocidadMejorado:
    """
    Detector que combina YOLO, MediaPipe Pose y detección de rostros
    para máxima precisión
    """
    
    def __init__(self):
        """
        Inicializa todos los detectores disponibles
        """
        print("🚀 Inicializando Detector Mejorado...")
        
        # 1. YOLO v8 para detección precisa
        self.yolo = None
        if YOLO_DISPONIBLE:
            try:
                print("   📥 Descargando YOLO v8...")
                # yolov8n.pt es el modelo más ligero y rápido
                self.yolo = YOLO('yolov8n.pt')
                print("   ✓ YOLO v8 cargado (DETECTOR PRINCIPAL)")
            except Exception as e:
                print(f"   ⚠️  Error cargando YOLO: {e}")
                self.yolo = None
        
        # 2. MediaPipe Pose para detección de pose humana
        try:
            print("   📥 Inicializando MediaPipe Pose...")
            mp_pose = mp.solutions.pose
            self.pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=0,  # 0=ligero, 1=medio, 2=pesado
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_pose = mp_pose
            print("   ✓ MediaPipe Pose cargado (DETECTOR SECUNDARIO)")
        except Exception as e:
            print(f"   ⚠️  Error cargando MediaPipe Pose: {e}")
            self.pose = None
        
        # 3. Detector de rostros Haar Cascade (respaldo)
        try:
            print("   📥 Cargando detector de rostros...")
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            print("   ✓ Detector de rostros cargado (RESPALDO)")
        except Exception as e:
            print(f"   ⚠️  Error cargando detector de rostros: {e}")
            self.face_cascade = None
        
        # Diccionario de personas rastreadas
        self.personas_rastreadas = {}
        self.siguiente_id = 0
        self.max_frames_sin_deteccion = 45  # Aumentado para mejor persistencia
        
        # Modo de calibración
        self.modo_calibracion = False
        self.puntos_calibracion = []
        
        print("✓ Detector Mejorado inicializado\n")
    
    def detectar_con_yolo(self, frame):
        """
        Detecta personas usando YOLO v8
        
        YOLO es uno de los detectores más precisos y rápidos
        
        Parámetros:
            frame: imagen BGR
        
        Retorna:
            lista de tuplas (x, y, w, h, confianza)
        """
        if self.yolo is None:
            return []
        
        try:
            # Ejecutar detección
            # verbose=False desactiva mensajes de progreso
            resultados = self.yolo(frame, verbose=False)
            
            detecciones = []
            
            # Procesar resultados
            for resultado in resultados:
                # boxes contiene las cajas detectadas
                boxes = resultado.boxes
                
                for box in boxes:
                    # Obtener clase y confianza
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    # Clase 0 = persona en COCO dataset
                    if cls == 0 and conf >= CONFIANZA_MINIMA:
                        # Obtener coordenadas
                        # xyxy = [x1, y1, x2, y2] (esquinas opuestas)
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        
                        # Convertir a formato (x, y, w, h)
                        x, y = int(x1), int(y1)
                        w, h = int(x2 - x1), int(y2 - y1)
                        
                        detecciones.append((x, y, w, h, conf))
            
            return detecciones
            
        except Exception as e:
            print(f"⚠️  Error en YOLO: {e}")
            return []
    
    def detectar_con_pose(self, frame):
        """
        Detecta personas usando MediaPipe Pose
        
        Pose detecta 33 puntos clave del cuerpo humano
        Funciona incluso con oclusiones parciales
        
        Parámetros:
            frame: imagen BGR
        
        Retorna:
            lista de tuplas (x, y, w, h, confianza)
        """
        if self.pose is None:
            return []
        
        try:
            # Convertir BGR a RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Procesar frame
            resultados = self.pose.process(frame_rgb)
            
            detecciones = []
            
            # Si se detectó pose
            if resultados.pose_landmarks:
                landmarks = resultados.pose_landmarks.landmark
                h, w = frame.shape[:2]
                
                # Obtener coordenadas de puntos clave
                puntos = []
                for lm in landmarks:
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    puntos.append((px, py))
                
                # Calcular bounding box que contenga todos los puntos
                puntos_array = np.array(puntos)
                x_min = int(np.min(puntos_array[:, 0]))
                y_min = int(np.min(puntos_array[:, 1]))
                x_max = int(np.max(puntos_array[:, 0]))
                y_max = int(np.max(puntos_array[:, 1]))
                
                # Agregar margen
                margen = 20
                x = max(0, x_min - margen)
                y = max(0, y_min - margen)
                w = min(w - x, x_max - x_min + 2*margen)
                h = min(h - y, y_max - y_min + 2*margen)
                
                # Confianza promedio de los landmarks visibles
                confianza = np.mean([lm.visibility for lm in landmarks])
                
                detecciones.append((x, y, w, h, confianza))
            
            return detecciones
            
        except Exception as e:
            print(f"⚠️  Error en Pose: {e}")
            return []
    
    def detectar_con_rostros(self, frame):
        """
        Detecta personas por sus rostros (método de respaldo)
        
        Parámetros:
            frame: imagen BGR
        
        Retorna:
            lista de tuplas (x, y, w, h, confianza)
        """
        if self.face_cascade is None:
            return []
        
        try:
            # Convertir a escala de grises
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detectar rostros
            rostros = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            detecciones = []
            
            for (x, y, w, h) in rostros:
                # Expandir bounding box para incluir cuerpo (estimación)
                # Asumimos que el rostro es ~1/8 de la altura total
                h_total = h * 8
                y_ajustado = max(0, y - int(h * 0.5))
                w_ajustado = w * 2
                x_ajustado = max(0, x - int(w * 0.5))
                
                detecciones.append((x_ajustado, y_ajustado, w_ajustado, h_total, 0.8))
            
            return detecciones
            
        except Exception as e:
            print(f"⚠️  Error en detector de rostros: {e}")
            return []
    
    def detectar_personas(self, frame):
        """
        Detecta personas usando todos los métodos disponibles
        Combina resultados para máxima robustez
        
        Parámetros:
            frame: imagen BGR
        
        Retorna:
            lista de diccionarios con detecciones
        """
        detecciones_combinadas = []
        
        # 1. YOLO (método principal - más preciso)
        detecciones_yolo = self.detectar_con_yolo(frame)
        for det in detecciones_yolo:
            detecciones_combinadas.append({
                'bbox': det[:4],
                'confianza': det[4],
                'metodo': 'YOLO',
                'prioridad': 1  # Mayor prioridad
            })
        
        # 2. MediaPipe Pose (secundario)
        detecciones_pose = self.detectar_con_pose(frame)
        for det in detecciones_pose:
            detecciones_combinadas.append({
                'bbox': det[:4],
                'confianza': det[4],
                'metodo': 'Pose',
                'prioridad': 2
            })
        
        # 3. Rostros (respaldo)
        if len(detecciones_combinadas) == 0:
            detecciones_rostros = self.detectar_con_rostros(frame)
            for det in detecciones_rostros:
                detecciones_combinadas.append({
                    'bbox': det[:4],
                    'confianza': det[4],
                    'metodo': 'Face',
                    'prioridad': 3
                })
        
        # Eliminar duplicados (detecciones que se solapan mucho)
        detecciones_finales = self.filtrar_duplicados(detecciones_combinadas)
        
        return detecciones_finales
    
    def filtrar_duplicados(self, detecciones):
        """
        Elimina detecciones duplicadas usando IoU (Intersection over Union)
        
        Parámetros:
            detecciones: lista de diccionarios con detecciones
        
        Retorna:
            lista filtrada sin duplicados
        """
        if len(detecciones) <= 1:
            return detecciones
        
        # Ordenar por prioridad y confianza
        detecciones_ordenadas = sorted(
            detecciones,
            key=lambda x: (x['prioridad'], -x['confianza'])
        )
        
        detecciones_finales = []
        
        for det in detecciones_ordenadas:
            # Verificar si se solapa mucho con alguna detección ya aceptada
            solapada = False
            
            for det_aceptada in detecciones_finales:
                iou = self.calcular_iou(det['bbox'], det_aceptada['bbox'])
                
                # Si IoU > 0.5, consideramos que es la misma persona
                if iou > 0.5:
                    solapada = True
                    break
            
            if not solapada:
                detecciones_finales.append(det)
        
        return detecciones_finales
    
    def calcular_iou(self, bbox1, bbox2):
        """
        Calcula Intersection over Union entre dos bounding boxes
        
        IoU = Área de intersección / Área de unión
        
        Parámetros:
            bbox1, bbox2: tuplas (x, y, w, h)
        
        Retorna:
            float: IoU entre 0 y 1
        """
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Calcular intersección
        x_izq = max(x1, x2)
        y_arriba = max(y1, y2)
        x_der = min(x1 + w1, x2 + w2)
        y_abajo = min(y1 + h1, y2 + h2)
        
        if x_der < x_izq or y_abajo < y_arriba:
            return 0.0
        
        area_interseccion = (x_der - x_izq) * (y_abajo - y_arriba)
        
        # Calcular unión
        area1 = w1 * h1
        area2 = w2 * h2
        area_union = area1 + area2 - area_interseccion
        
        return area_interseccion / area_union if area_union > 0 else 0.0
    
    def calcular_centro(self, bbox):
        """Calcula el centro de un bounding box"""
        x, y, w, h = bbox
        return (x + w // 2, y + h // 2)
    
    def actualizar_tracking(self, detecciones):
        """
        Actualiza tracking de personas con las nuevas detecciones
        
        Parámetros:
            detecciones: lista de diccionarios con detecciones
        """
        # Marcar todas como no detectadas
        for persona in self.personas_rastreadas.values():
            persona.marcar_no_detectada()
        
        # Lista de detecciones asignadas
        asignadas = [False] * len(detecciones)
        
        # Asociar con personas existentes
        for id_p, persona in list(self.personas_rastreadas.items()):
            # Predecir posición usando Filtro de Kalman
            pos_predicha = persona.predecir_posicion()
            
            mejor_dist = float('inf')
            mejor_idx = -1
            
            for i, det in enumerate(detecciones):
                if asignadas[i]:
                    continue
                
                centro = self.calcular_centro(det['bbox'])
                dist = math.sqrt(
                    (centro[0] - pos_predicha[0])**2 + 
                    (centro[1] - pos_predicha[1])**2
                )
                
                if dist < mejor_dist and dist < UMBRAL_DISTANCIA:
                    mejor_dist = dist
                    mejor_idx = i
            
            if mejor_idx != -1:
                det = detecciones[mejor_idx]
                centro = self.calcular_centro(det['bbox'])
                persona.actualizar_posicion(
                    centro,
                    bbox=det['bbox'],
                    confianza=det['confianza'],
                    metodo=det['metodo']
                )
                asignadas[mejor_idx] = True
        
        # Crear nuevas personas
        for i, det in enumerate(detecciones):
            if not asignadas[i]:
                centro = self.calcular_centro(det['bbox'])
                nueva = PersonaRastreadaMejorada(
                    self.siguiente_id,
                    centro,
                    bbox=det['bbox']
                )
                nueva.confianza = det['confianza']
                nueva.metodo_deteccion = det['metodo']
                self.personas_rastreadas[self.siguiente_id] = nueva
                self.siguiente_id += 1
        
        # Eliminar personas perdidas
        ids_eliminar = []
        for id_p, persona in self.personas_rastreadas.items():
            if persona.frames_sin_deteccion > self.max_frames_sin_deteccion:
                ids_eliminar.append(id_p)
        
        for id_p in ids_eliminar:
            del self.personas_rastreadas[id_p]
    
    def dibujar_detecciones(self, frame, detecciones):
        """
        Dibuja detecciones y velocidades en el frame
        
        Parámetros:
            frame: imagen donde dibujar
            detecciones: lista de detecciones
        """
        for det in detecciones:
            x, y, w, h = det['bbox']
            centro = self.calcular_centro(det['bbox'])
            
            # Buscar persona rastreada correspondiente
            persona = None
            for p in self.personas_rastreadas.values():
                pos = p.obtener_posicion_actual()
                dist = math.sqrt(
                    (centro[0] - pos[0])**2 + 
                    (centro[1] - pos[1])**2
                )
                if dist < 50:
                    persona = p
                    break
            
            if persona:
                # Color según método de detección
                if persona.metodo_deteccion == "YOLO":
                    color_bbox = (0, 255, 0)  # Verde
                elif persona.metodo_deteccion == "Pose":
                    color_bbox = (255, 0, 255)  # Magenta
                else:
                    color_bbox = (255, 165, 0)  # Naranja
                
                # Dibujar bounding box con grosor según confianza
                grosor = int(2 + persona.confianza * 2)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color_bbox, grosor)
                
                # Obtener velocidad
                velocidad = persona.obtener_velocidad_promedio()
                
                # Dibujar información superior
                texto_id = f"ID:{persona.id} [{persona.metodo_deteccion}]"
                cv2.putText(frame, texto_id, 
                          (x, y-40), cv2.FONT_HERSHEY_SIMPLEX, 
                          0.6, color_bbox, 2)
                
                texto_conf = f"Conf: {persona.confianza*100:.0f}%"
                cv2.putText(frame, texto_conf, 
                          (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 
                          0.5, color_bbox, 1)
                
                # Dibujar velocidad con fondo
                texto_vel = f"{velocidad:.1f} KM/H"
                (tw, th), _ = cv2.getTextSize(
                    texto_vel, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
                )
                
                # Fondo semi-transparente
                overlay = frame.copy()
                cv2.rectangle(overlay, (x-5, y-5), (x+tw+10, y-th-10), 
                            (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
                
                # Texto de velocidad
                cv2.putText(frame, texto_vel, 
                          (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 
                          1.0, COLOR_VELOCIDAD, 2)
                
                # Dibujar trayectoria suavizada
                if len(persona.posiciones) > 2:
                    puntos = list(persona.posiciones)
                    for i in range(len(puntos) - 1):
                        # Grosor disminuye para puntos antiguos
                        grosor_linea = max(1, int(3 * (i / len(puntos))))
                        cv2.line(frame, puntos[i], puntos[i+1], 
                               COLOR_TRAYECTORIA, grosor_linea)
                    
                    # Círculo en posición actual
                    cv2.circle(frame, puntos[-1], 5, COLOR_VELOCIDAD, -1)
        
        return frame
    
    def modo_calibracion_interactiva(self, frame):
        """
        Modo interactivo para calibrar PIXELS_POR_METRO
        
        El usuario hace clic en dos puntos separados por una distancia conocida
        
        Parámetros:
            frame: imagen actual
        """
        if not self.modo_calibracion:
            return frame
        
        frame_copia = frame.copy()
        
        # Instrucciones
        cv2.putText(frame_copia, "MODO CALIBRACION", 
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                   1.0, (0, 255, 255), 2)
        cv2.putText(frame_copia, "Click en 2 puntos separados por distancia conocida", 
                   (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 1)
        cv2.putText(frame_copia, f"Distancia: {DISTANCIA_REFERENCIA_METROS}m", 
                   (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 1)
        cv2.putText(frame_copia, "Presiona 'M' para cancelar", 
                   (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 1)
        
        # Dibujar puntos seleccionados
        for i, punto in enumerate(self.puntos_calibracion):
            cv2.circle(frame_copia, punto, 8, (0, 255, 255), -1)
            cv2.putText(frame_copia, f"P{i+1}", 
                       (punto[0]+10, punto[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Si hay 2 puntos, dibujar línea y calcular
        if len(self.puntos_calibracion) == 2:
            cv2.line(frame_copia, 
                    self.puntos_calibracion[0], 
                    self.puntos_calibracion[1], 
                    (0, 255, 255), 2)
            
            # Calcular distancia en píxeles
            dx = self.puntos_calibracion[1][0] - self.puntos_calibracion[0][0]
            dy = self.puntos_calibracion[1][1] - self.puntos_calibracion[0][1]
            dist_pixeles = math.sqrt(dx**2 + dy**2)
            
            # Calcular nuevo PIXELS_POR_METRO
            nuevo_ppm = dist_pixeles / DISTANCIA_REFERENCIA_METROS
            
            cv2.putText(frame_copia, f"Distancia: {dist_pixeles:.1f} pixeles", 
                       (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)
            cv2.putText(frame_copia, f"Nuevo PPM: {nuevo_ppm:.1f}", 
                       (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)
            cv2.putText(frame_copia, "Presiona ENTER para aceptar", 
                       (20, 260), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)
        
        return frame_copia
    
    def procesar_frame(self, frame):
        """
        Procesa un frame completo: detecta, rastrea y dibuja
        
        Parámetros:
            frame: imagen a procesar
        
        Retorna:
            frame procesado
        """
        # Detectar personas con todos los métodos
        detecciones = self.detectar_personas(frame)
        
        # Actualizar tracking
        self.actualizar_tracking(detecciones)
        
        # Dibujar detecciones
        frame_procesado = self.dibujar_detecciones(frame, detecciones)
        
        # Mostrar información general
        num_personas = len(self.personas_rastreadas)
        cv2.putText(frame_procesado, f"Personas: {num_personas}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.8, (255, 255, 255), 2)
        
        # Mostrar métodos disponibles
        metodos = []
        if self.yolo: metodos.append("YOLO")
        if self.pose: metodos.append("Pose")
        if self.face_cascade: metodos.append("Face")
        
        cv2.putText(frame_procesado, f"Detectores: {', '.join(metodos)}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 1)
        
        cv2.putText(frame_procesado, f"Calibracion: {PIXELS_POR_METRO:.1f} px/m", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 1)
        
        # Modo calibración si está activo
        if self.modo_calibracion:
            frame_procesado = self.modo_calibracion_interactiva(frame_procesado)
        
        return frame_procesado

# ============================================================================
# FUNCIONES DE CALLBACK PARA CALIBRACIÓN
# ============================================================================

detector_global = None  # Variable global para acceder en callback

def mouse_callback(event, x, y, flags, param):
    """
    Callback para clicks del mouse durante calibración
    
    Parámetros:
        event: tipo de evento del mouse
        x, y: coordenadas del click
        flags: flags adicionales
        param: parámetros adicionales
    """
    global detector_global
    
    if detector_global is None or not detector_global.modo_calibracion:
        return
    
    # Click izquierdo
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(detector_global.puntos_calibracion) < 2:
            detector_global.puntos_calibracion.append((x, y))
            print(f"✓ Punto {len(detector_global.puntos_calibracion)} marcado: ({x}, {y})")

# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """
    Función principal mejorada con múltiples detectores
    """
    global detector_global, PIXELS_POR_METRO, DISTANCIA_REFERENCIA_METROS
    
    print("\n" + "=" * 70)
    print("DETECTOR DE VELOCIDAD MEJORADO")
    print("=" * 70)
    print("\n🎯 Métodos de detección:")
    print("  1️⃣  YOLO v8 (ultralytics) - PRINCIPAL")
    print("  2️⃣  MediaPipe Pose - SECUNDARIO")
    print("  3️⃣  Haar Cascade (rostros) - RESPALDO")
    print("  4️⃣  Filtro de Kalman - TRACKING SUAVIZADO")
    print("=" * 70)
    
    # Crear detector
    detector = DetectorVelocidadMejorado()
    detector_global = detector
    
    # Abrir cámara
    print("\n📹 Abriendo cámara web...")
    camara = cv2.VideoCapture(0)
    
    if not camara.isOpened():
        print("❌ Error: No se pudo abrir la cámara")
        return
    
    # Configurar resolución
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("✓ Cámara abierta correctamente")
    print("\n" + "=" * 70)
    print("💡 CONTROLES:")
    print("=" * 70)
    print("  [Q] - Salir")
    print("  [S] - Guardar captura")
    print("  [M] - Modo calibración (medir PIXELS_POR_METRO)")
    print("  [+] - Aumentar distancia de referencia")
    print("  [-] - Disminuir distancia de referencia")
    print("  [R] - Resetear tracking")
    print("  [ENTER] - Confirmar calibración")
    print("=" * 70)
    print("\n🎬 Sistema en ejecución...\n")
    
    # Nombre de ventana
    nombre_ventana = "Detector Mejorado - Presiona Q para salir"
    cv2.namedWindow(nombre_ventana)
    
    # Configurar callback del mouse
    cv2.setMouseCallback(nombre_ventana, mouse_callback)
    
    # Contadores
    contador_frames = 0
    tiempo_inicio = time.time()
    fps = 0
    
    # Loop principal
    while True:
        ret, frame = camara.read()
        
        if not ret:
            print("⚠️  Error al capturar frame")
            break
        
        # Procesar frame
        frame_procesado = detector.procesar_frame(frame)
        
        # Calcular FPS cada 30 frames
        contador_frames += 1
        if contador_frames % 30 == 0:
            tiempo_transcurrido = time.time() - tiempo_inicio
            fps = 30 / tiempo_transcurrido if tiempo_transcurrido > 0 else 0
            tiempo_inicio = time.time()
        
        # Mostrar FPS
        cv2.putText(frame_procesado, f"FPS: {fps:.1f}", 
                   (frame_procesado.shape[1] - 150, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Mostrar frame
        cv2.imshow(nombre_ventana, frame_procesado)
        
        # Procesar teclas
        tecla = cv2.waitKey(1) & 0xFF
        
        # Q: Salir
        if tecla == ord('q') or tecla == ord('Q'):
            print("\n👋 Saliendo...")
            break
        
        # S: Guardar captura
        elif tecla == ord('s') or tecla == ord('S'):
            timestamp = int(time.time())
            nombre = f"captura_mejorado_{timestamp}.jpg"
            cv2.imwrite(nombre, frame_procesado)
            print(f"📸 Captura guardada: {nombre}")
        
        # M: Modo calibración
        elif tecla == ord('m') or tecla == ord('M'):
            detector.modo_calibracion = not detector.modo_calibracion
            detector.puntos_calibracion = []
            
            if detector.modo_calibracion:
                print("\n📏 MODO CALIBRACIÓN ACTIVADO")
                print("   1. Haz click en 2 puntos separados por distancia conocida")
                print("   2. Presiona ENTER para confirmar")
                print("   3. Presiona M para cancelar")
            else:
                print("✓ Modo calibración desactivado")
        
        # ENTER: Confirmar calibración
        elif tecla == 13:  # Enter
            if detector.modo_calibracion and len(detector.puntos_calibracion) == 2:
                p1, p2 = detector.puntos_calibracion
                dist_pixeles = math.sqrt(
                    (p2[0] - p1[0])**2 + (p2[1] - p1[1])**2
                )
                PIXELS_POR_METRO = dist_pixeles / DISTANCIA_REFERENCIA_METROS
                
                print(f"\n✓ CALIBRACIÓN ACTUALIZADA:")
                print(f"  • Distancia en píxeles: {dist_pixeles:.1f}")
                print(f"  • Distancia real: {DISTANCIA_REFERENCIA_METROS:.1f} metros")
                print(f"  • Nuevo PIXELS_POR_METRO: {PIXELS_POR_METRO:.1f}")
                
                detector.modo_calibracion = False
                detector.puntos_calibracion = []
        
        # +: Aumentar distancia de referencia
        elif tecla == ord('+') or tecla == ord('='):
            DISTANCIA_REFERENCIA_METROS += 0.5
            print(f"📏 Distancia referencia: {DISTANCIA_REFERENCIA_METROS:.1f}m")
        
        # -: Disminuir distancia de referencia
        elif tecla == ord('-') or tecla == ord('_'):
            DISTANCIA_REFERENCIA_METROS = max(0.5, DISTANCIA_REFERENCIA_METROS - 0.5)
            print(f"📏 Distancia referencia: {DISTANCIA_REFERENCIA_METROS:.1f}m")
        
        # R: Resetear tracking
        elif tecla == ord('r') or tecla == ord('R'):
            detector.personas_rastreadas.clear()
            detector.siguiente_id = 0
            print("🔄 Tracking reseteado")
    
    # Liberar recursos
    camara.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 70)
    print("✅ PROGRAMA FINALIZADO")
    print("=" * 70)
    print(f"📊 Estadísticas:")
    print(f"  • Total frames procesados: {contador_frames}")
    print(f"  • FPS promedio: {fps:.1f}")
    print(f"  • PIXELS_POR_METRO final: {PIXELS_POR_METRO:.1f}")
    print("\n")

# ============================================================================
# PUNTO DE ENTRADA
# ============================================================================

if __name__ == "__main__":
    main()
