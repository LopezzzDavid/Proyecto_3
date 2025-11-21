import os, time, requests, threading, hashlib
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from webdriver_manager.chrome import ChromeDriverManager
from PIL import Image
from io import BytesIO

# 10 elementos electrónicos de medición / visualización
ELEMENTOS = [
    "multimetro_digital",
    "osciloscopio",
    "generador_de_señales",
    "analizador_de_espectro",
    "pinza_amperimetrica",
    "motor_monofasico",
    "puntas_de_osciloscopio",
    "tarjeta_raspberri_pi_3",
    "fuente_de_alimentación_regulable",
    "analizador_de_red"
]

IMGS_PER_ELEMENT = 400
MAX_WORKERS = 6

# === MUTEX Y SEMÁFOROS ===
mutex_consola = threading.Lock()
mutex_carpetas = threading.Lock()
semaforo_red = threading.Semaphore(5)
semaforo_drivers = threading.Semaphore(MAX_WORKERS)

# Contador global de imágenes descargadas
total_descargadas = 0
total_rechazadas = 0  # NUEVO: contador de imágenes rechazadas
mutex_contador = threading.Lock()

# NUEVO: Diccionario para almacenar hashes de imágenes y evitar duplicados
hashes_imagenes = {}
mutex_hashes = threading.Lock()


def log_seguro(mensaje):
    """
    Imprime mensajes en la consola de forma segura.
    
    Explicación detallada:
    - 'with mutex_consola:' asegura que solo un hilo pueda imprimir a la vez
    - Esto evita que los mensajes se mezclen cuando varios hilos intentan imprimir simultáneamente
    """
    with mutex_consola:
        print(mensaje)


def incrementar_contador(tipo="descargada"):
    """
    Incrementa los contadores globales de forma segura.
    
    Explicación detallada:
    - 'global' permite modificar variables definidas fuera de la función
    - 'with mutex_contador:' asegura que solo un hilo pueda modificar el contador a la vez
    - Esto previene condiciones de carrera donde dos hilos podrían leer el mismo valor
    """
    global total_descargadas, total_rechazadas
    with mutex_contador:
        if tipo == "descargada":
            total_descargadas += 1
        elif tipo == "rechazada":
            total_rechazadas += 1


def crear_carpeta_segura(carpeta):
    """
    Crea carpetas de forma segura usando mutex.
    
    Explicación detallada:
    - 'os.makedirs' crea la carpeta si no existe
    - 'exist_ok=True' evita errores si la carpeta ya existe
    - El mutex previene que dos hilos intenten crear la misma carpeta simultáneamente
    """
    with mutex_carpetas:
        os.makedirs(carpeta, exist_ok=True)


def calcular_hash_imagen(contenido):
    """
    NUEVA FUNCIÓN: Calcula un hash único para cada imagen.
    
    Explicación detallada:
    - Un hash es como una "huella digital" única de la imagen
    - 'hashlib.md5()' crea un objeto que puede generar un hash MD5
    - '.update(contenido)' procesa el contenido de la imagen
    - '.hexdigest()' retorna el hash en formato hexadecimal (letras y números)
    - Dos imágenes idénticas siempre tendrán el mismo hash
    - Esto nos permite detectar duplicados incluso si tienen URLs diferentes
    """
    return hashlib.md5(contenido).hexdigest()


def es_imagen_duplicada(hash_imagen, elemento):
    """
    NUEVA FUNCIÓN: Verifica si una imagen ya fue descargada.
    
    Explicación detallada:
    - Usa un diccionario global 'hashes_imagenes' que almacena todos los hashes
    - La clave del diccionario es el nombre del elemento
    - El valor es un conjunto (set) de hashes de imágenes ya descargadas
    - El mutex asegura que solo un hilo pueda consultar/modificar el diccionario a la vez
    - Retorna True si el hash ya existe (es duplicado), False si es nueva
    """
    with mutex_hashes:
        if elemento not in hashes_imagenes:
            # Si es la primera imagen de este elemento, crear un conjunto vacío
            hashes_imagenes[elemento] = set()
        
        # Verificar si el hash ya existe
        if hash_imagen in hashes_imagenes[elemento]:
            return True  # Es duplicado
        else:
            # Agregar el hash al conjunto para futuras verificaciones
            hashes_imagenes[elemento].add(hash_imagen)
            return False  # Es imagen nueva


def validar_dimensiones_imagen(contenido, min_ancho=200, min_alto=200):
    """
    NUEVA FUNCIÓN: Valida que la imagen tenga dimensiones mínimas aceptables.
    
    Explicación detallada:
    - 'BytesIO(contenido)' convierte los bytes de la imagen en un objeto similar a un archivo
    - 'Image.open()' de la librería PIL abre la imagen para analizarla
    - 'img.size' retorna una tupla (ancho, alto) con las dimensiones en píxeles
    - Rechazamos imágenes muy pequeñas porque probablemente son iconos, miniaturas o banners
    - Retorna True si las dimensiones son aceptables, False si no lo son
    """
    try:
        # Abrir la imagen desde los bytes descargados
        img = Image.open(BytesIO(contenido))
        
        # Obtener dimensiones: ancho y alto en píxeles
        ancho, alto = img.size
        
        # Verificar si cumple los requisitos mínimos
        if ancho >= min_ancho and alto >= min_alto:
            return True, ancho, alto
        else:
            return False, ancho, alto
            
    except Exception as e:
        # Si hay error al abrir la imagen (archivo corrupto, etc.)
        log_seguro(f"   Error validando dimensiones: {str(e)[:50]}")
        return False, 0, 0


def validar_relacion_aspecto(ancho, alto, max_ratio=4.0):
    """
    NUEVA FUNCIÓN: Valida que la imagen no sea demasiado alargada.
    
    Explicación detallada:
    - La relación de aspecto es ancho dividido alto (o viceversa)
    - Imágenes tipo banner suelen tener relaciones muy altas (ej: 1200x100 = 12.0)
    - Las fotos de productos normalmente son más cuadradas (ej: 800x600 = 1.33)
    - 'max(ancho/alto, alto/ancho)' siempre da un valor >= 1.0
    - Si ese valor supera max_ratio, probablemente es un banner o imagen decorativa
    - Retorna True si la relación es aceptable, False si es muy alargada
    """
    try:
        # Calcular la relación de aspecto (siempre >= 1.0)
        ratio = max(ancho / alto, alto / ancho)
        
        # Verificar si está dentro del límite aceptable
        return ratio <= max_ratio
        
    except:
        # Si hay división por cero u otro error
        return False


def contiene_palabras_clave(url, elemento):
    """
    NUEVA FUNCIÓN: Verifica si la URL contiene palabras relacionadas al producto.
    
    Explicación detallada:
    - Convierte todo a minúsculas para comparación sin distinción de mayúsculas
    - Separa el nombre del elemento en palabras individuales
    - Busca cada palabra en la URL
    - Si al menos una palabra clave está presente, retorna True
    - Ejemplo: para "multimetro digital", busca "multimetro" o "digital" en la URL
    - Esto ayuda a filtrar URLs de sitios comerciales que nombran sus productos
    """
    url_lower = url.lower()
    palabras = elemento.lower().split()
    
    # Verificar si alguna palabra clave está en la URL
    for palabra in palabras:
        if len(palabra) > 3 and palabra in url_lower:  # Ignorar palabras muy cortas
            return True
    
    return False


def filtrar_url_por_dominio(url):
    """
    NUEVA FUNCIÓN: Filtra URLs de dominios no deseados.
    
    Explicación detallada:
    - Define una lista de dominios que típicamente no tienen imágenes de productos
    - Estos dominios suelen tener logos, iconos, o imágenes genéricas
    - '.lower()' convierte a minúsculas para comparación consistente
    - Retorna True si la URL es de un dominio permitido, False si debe rechazarse
    """
    dominios_excluir = [
        'gstatic.com',
        'googleusercontent.com',
        'ggpht.com',
        'ytimg.com',
        'facebook.com',
        'fbcdn.net',
        'doubleclick.net',
        'ads',  # Cualquier URL con "ads" probablemente es publicidad
        'banner',
        'logo',
        'icon'
    ]
    
    url_lower = url.lower()
    
    # Verificar si la URL contiene algún dominio/palabra a excluir
    for dominio in dominios_excluir:
        if dominio in url_lower:
            return False  # Rechazar esta URL
    
    return True  # URL permitida


def descargar_imagen(src, ruta_destino, elemento, indice):
    """
    Descarga una imagen aplicando MÚLTIPLES FILTROS de validación.
    
    Explicación detallada de las mejoras:
    1. Filtro de dominio: Rechaza URLs de sitios no deseados
    2. Filtro de tamaño de archivo: Rechaza archivos muy pequeños
    3. Filtro de dimensiones: Rechaza imágenes muy pequeñas (iconos/miniaturas)
    4. Filtro de relación de aspecto: Rechaza banners muy alargados
    5. Filtro de duplicados: Rechaza imágenes idénticas ya descargadas
    6. Filtro de palabras clave: Prioriza URLs que mencionan el producto
    
    Cada filtro tiene un propósito específico para asegurar calidad.
    """
    semaforo_red.acquire()  # Limitar accesos concurrentes a la red
    
    try:
        # FILTRO 1: Verificar dominio antes de descargar
        if not filtrar_url_por_dominio(src):
            log_seguro(f"✗ ({elemento}) #{indice} dominio rechazado")
            incrementar_contador("rechazada")
            return False
        
        # Configurar headers para simular navegador real
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        # Descargar la imagen
        r = requests.get(src, timeout=15, headers=headers, stream=True)
        
        if r.status_code == 200:
            contenido = r.content
            
            # FILTRO 2: Tamaño mínimo de archivo (5KB)
            # Imágenes muy pequeñas suelen ser iconos o miniaturas de baja calidad
            if len(contenido) < 5000:
                log_seguro(f"✗ ({elemento}) #{indice} archivo muy pequeño ({len(contenido)} bytes)")
                incrementar_contador("rechazada")
                return False
            
            # FILTRO 3: Validar dimensiones de la imagen
            # Solo aceptamos imágenes de al menos 200x200 píxeles
            es_valida, ancho, alto = validar_dimensiones_imagen(contenido, min_ancho=200, min_alto=200)
            if not es_valida:
                log_seguro(f"✗ ({elemento}) #{indice} dimensiones rechazadas ({ancho}x{alto})")
                incrementar_contador("rechazada")
                return False
            
            # FILTRO 4: Validar relación de aspecto
            # Rechazamos imágenes muy alargadas (banners)
            if not validar_relacion_aspecto(ancho, alto, max_ratio=4.0):
                ratio = max(ancho/alto, alto/ancho)
                log_seguro(f"✗ ({elemento}) #{indice} relación aspecto rechazada ({ratio:.2f})")
                incrementar_contador("rechazada")
                return False
            
            # FILTRO 5: Verificar duplicados por hash
            # Evitamos descargar la misma imagen dos veces
            hash_img = calcular_hash_imagen(contenido)
            if es_imagen_duplicada(hash_img, elemento):
                log_seguro(f"✗ ({elemento}) #{indice} duplicado detectado")
                incrementar_contador("rechazada")
                return False
            
            # FILTRO 6 (OPCIONAL): Bonus si la URL contiene palabras clave
            # No rechazamos, pero lo registramos para información
            tiene_palabras = contiene_palabras_clave(src, elemento)
            marca_palabras = "🎯" if tiene_palabras else ""
            
            # Si pasó todos los filtros, guardar la imagen
            with open(ruta_destino, "wb") as f:
                f.write(contenido)
            
            size_kb = len(contenido) / 1024
            log_seguro(f"✓ ({elemento}) #{indice} {marca_palabras} OK - {ancho}x{alto} ({size_kb:.1f}KB)")
            incrementar_contador("descargada")
            return True
            
        else:
            log_seguro(f"✗ ({elemento}) #{indice} error HTTP {r.status_code}")
            incrementar_contador("rechazada")
            return False
            
    except Exception as e:
        log_seguro(f"✗ ({elemento}) #{indice} error: {str(e)[:50]}")
        incrementar_contador("rechazada")
        return False
        
    finally:
        semaforo_red.release()  # Liberar el semáforo para otros hilos


def extraer_urls_de_pagina(driver):
    """
    Extrae URLs de imágenes aplicando filtros básicos.
    
    Las mejoras están explicadas en las funciones de filtrado.
    Esta función se mantiene mayormente igual, solo agregamos validación de dominios.
    """
    urls_encontradas = []
    
    try:
        # MÉTODO 1: Extraer URLs del código JavaScript
        script = """
        var urls = [];
        var scripts = document.getElementsByTagName('script');
        for (var i = 0; i < scripts.length; i++) {
            var content = scripts[i].textContent;
            var matches = content.match(/https?:\/\/[^"'\\s]+\.(?:jpg|jpeg|png|webp)/gi);
            if (matches) {
                urls = urls.concat(matches);
            }
        }
        return urls;
        """
        urls_js = driver.execute_script(script)
        
        # Filtrar URLs válidas
        for url in urls_js:
            if filtrar_url_por_dominio(url):
                if url not in urls_encontradas:
                    urls_encontradas.append(url)
        
        log_seguro(f"   Método JS encontró: {len(urls_encontradas)} URLs")
        
    except Exception as e:
        log_seguro(f"   Error en extracción JS: {str(e)[:50]}")
    
    # MÉTODO 2: Hacer clic en miniaturas
    try:
        thumbnails = driver.find_elements(By.CSS_SELECTOR, "img")
        log_seguro(f"   Encontradas {len(thumbnails)} miniaturas, haciendo clics...")
        
        for idx, thumb in enumerate(thumbnails[:50]):
            try:
                driver.execute_script("arguments[0].scrollIntoView(true);", thumb)
                time.sleep(0.3)
                thumb.click()
                time.sleep(0.8)
                
                selectores_img_grande = [
                    "img.sFlh5c",
                    "img.iPVvYb", 
                    "img[jsname]",
                    "a[jsname] img",
                    "div[data-ri] img"
                ]
                
                for selector in selectores_img_grande:
                    try:
                        imgs_grandes = driver.find_elements(By.CSS_SELECTOR, selector)
                        for img in imgs_grandes:
                            src = img.get_attribute("src")
                            if src and src.startswith("http") and "base64" not in src:
                                if filtrar_url_por_dominio(src):
                                    if src not in urls_encontradas:
                                        urls_encontradas.append(src)
                    except:
                        continue
            except:
                continue
        
        log_seguro(f"   Total de URLs extraídas: {len(urls_encontradas)}")
        
    except Exception as e:
        log_seguro(f"   Error en extracción por clic: {str(e)[:50]}")
    
    return urls_encontradas


def procesar_elemento(elemento):
    """
    Procesa un elemento usando Selenium.
    
    Esta función se mantiene igual, los filtros están en descargar_imagen().
    """
    carpeta = elemento.replace(" ", "_")
    crear_carpeta_segura(carpeta)
    
    log_seguro(f"\n{'='*60}")
    log_seguro(f"🔍 Buscando: {elemento}")
    log_seguro(f"{'='*60}")
    
    semaforo_drivers.acquire()
    driver = None
    
    try:
        options = webdriver.ChromeOptions()
        options.add_argument('--disable-blink-features=AutomationControlled')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        options.add_argument('--start-maximized')
        prefs = {"profile.managed_default_content_settings.images": 2}
        options.add_experimental_option("prefs", prefs)
        
        driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()),
            options=options
        )
        
        url = f"https://www.google.com/search?q={elemento}&tbm=isch&safe=off"
        driver.get(url)
        time.sleep(3)
        
        log_seguro(f"📄 Página cargada, extrayendo URLs...")
        
        # Hacer scroll
        for i in range(10):
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(1)
            
            try:
                boton_mas = driver.find_element(By.CSS_SELECTOR, "input[value='Mostrar más resultados']")
                boton_mas.click()
                time.sleep(2)
            except:
                pass
        
        urls = extraer_urls_de_pagina(driver)
        log_seguro(f"✅ URLs extraídas: {len(urls)}")
        
        if len(urls) == 0:
            log_seguro(f"⚠️  NO SE ENCONTRARON URLs para {elemento}")
            return
        
        # Descargar imágenes
        hilos_descarga = []
        count = 0
        
        for url in urls:
            if count >= IMGS_PER_ELEMENT:
                break
            
            ruta_destino = f"{carpeta}/{count}.jpg"
            
            hilo = threading.Thread(
                target=descargar_imagen,
                args=(url, ruta_destino, elemento, count)
            )
            hilos_descarga.append(hilo)
            hilo.start()
            count += 1
            
            if count % 10 == 0:
                time.sleep(0.5)
        
        for hilo in hilos_descarga:
            hilo.join()
        
        log_seguro(f"🎉 COMPLETADO: {elemento}")
        
    except Exception as e:
        log_seguro(f"❌ Error procesando {elemento}: {str(e)}")
    
    finally:
        if driver:
            driver.quit()
        semaforo_drivers.release()


def main():
    """
    Función principal - ahora muestra estadísticas de filtrado.
    """
    log_seguro("\n" + "="*60)
    log_seguro("🚀 DESCARGADOR CON FILTRADO INTELIGENTE")
    log_seguro("="*60 + "\n")
    
    inicio = time.time()
    
    hilos_principales = []
    
    for elemento in ELEMENTOS:
        hilo = threading.Thread(target=procesar_elemento, args=(elemento,))
        hilos_principales.append(hilo)
        hilo.start()
        time.sleep(2)
    
    for hilo in hilos_principales:
        hilo.join()
    
    fin = time.time()
    
    # Calcular estadísticas
    total_procesadas = total_descargadas + total_rechazadas
    tasa_aprobacion = (total_descargadas / max(total_procesadas, 1)) * 100
    
    log_seguro(f"\n{'='*60}")
    log_seguro(f"✅ ¡PROCESO COMPLETADO!")
    log_seguro(f"📊 Imágenes descargadas: {total_descargadas}")
    log_seguro(f"❌ Imágenes rechazadas: {total_rechazadas}")
    log_seguro(f"📈 Tasa de aprobación: {tasa_aprobacion:.1f}%")
    log_seguro(f"⏱️  Tiempo total: {fin - inicio:.2f} segundos")
    log_seguro(f"⏱️  Promedio por imagen: {(fin - inicio) / max(total_descargadas, 1):.2f}s")
    log_seguro(f"{'='*60}\n")


if __name__ == "__main__":
    main()
