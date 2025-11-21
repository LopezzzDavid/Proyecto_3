# Paso 1: Usar una imagen base de Python
# Esta imagen ya tiene Python 3.11 instalado
FROM python:3.11-slim

# Paso 2: Instalar dependencias del sistema necesarias para OpenCV
# Estas librerías permiten que OpenCV funcione correctamente
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1 \
    ffmpeg \
    libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# Explicación:
# - apt-get update: actualiza la lista de paquetes
# - apt-get install -y: instala los paquetes sin preguntar
# - libglib2.0-0, libsm6, etc.: librerías que OpenCV necesita
# - libgl1: reemplaza a libgl1-mesa-glx (nombre actualizado en Debian 13)
# - ffmpeg: para procesar videos
# - libopencv-dev: dependencias adicionales de OpenCV
# - rm -rf /var/lib/apt/lists/*: limpia archivos temporales (reduce tamaño)

# Paso 3: Establecer el directorio de trabajo
# Todo el código se copiará aquí dentro del contenedor
WORKDIR /app

# Explicación:
# - WORKDIR crea la carpeta /app dentro del contenedor
# - Todos los comandos siguientes se ejecutan desde /app

# Paso 4: Copiar el archivo de dependencias primero
# Esto aprovecha el caché de Docker para no reinstalar todo cada vez
COPY requirements.txt .

# Explicación:
# - COPY toma el archivo de tu computador y lo pone en el contenedor
# - requirements.txt se copia a /app/requirements.txt
# - El punto (.) significa "en el directorio actual" (/app)

# Paso 5: Instalar las dependencias de Python
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Explicación:
# - pip install --upgrade pip: actualiza pip a la última versión
# - --no-cache-dir: no guarda archivos temporales (ahorra espacio)
# - -r requirements.txt: instala todo lo que lista ese archivo

# Paso 6: Copiar TODO el proyecto al contenedor
COPY . .

# Explicación:
# - El primer punto (.) es "todo en tu carpeta local"
# - El segundo punto (.) es "copiar a /app en el contenedor"
# - Esto copia todas tus carpetas: dataset, modelos, logs, etc.

# Paso 7: Crear carpetas necesarias si no existen
RUN mkdir -p logs dataset/train dataset/test modelos

# Explicación:
# - mkdir -p: crea carpetas (no da error si ya existen)
# - Asegura que estas carpetas estén disponibles en el contenedor

# Paso 8: Exponer el puerto de Streamlit
EXPOSE 8501

# Explicación:
# - EXPOSE documenta que el contenedor usa el puerto 8501
# - Streamlit escucha en este puerto por defecto

# Paso 9: Configurar Streamlit para que funcione en Docker
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Explicación de cada variable:
# - STREAMLIT_SERVER_PORT=8501: puerto donde corre Streamlit
# - STREAMLIT_SERVER_ADDRESS=0.0.0.0: acepta conexiones de cualquier IP
# - STREAMLIT_SERVER_HEADLESS=true: modo sin interfaz gráfica
# - STREAMLIT_BROWSER_GATHER_USAGE_STATS=false: no envía estadísticas

# Paso 10: Comando para ejecutar la aplicación
CMD ["streamlit", "run", "sistema_completo.py"]

# Explicación:
# - CMD define el comando que se ejecuta al iniciar el contenedor
# - streamlit run sistema_completo.py: ejecuta tu aplicación principal
# - Puedes cambiar "sistema_completo.py" por el archivo que quieras ejecutar
