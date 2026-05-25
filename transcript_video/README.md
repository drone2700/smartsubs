# Extractor y transcriptor de Reels

Interfaz grafica en Streamlit para extraer metadata de Reels de Facebook, descargar el audio con `yt-dlp`, transcribirlo con Whisper, mostrar los resultados en pantalla y guardarlos en una base local SQLite.

## Requisitos

- Python 3.10 o superior
- FFmpeg instalado y disponible en el PATH
- Dependencias de Python instaladas desde `requirements.txt`

## Instalacion

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si Windows muestra un error de permisos relacionado con la cache de `pip`, usa:

```powershell
pip install --user --no-cache-dir -r requirements.txt
```

## Ejecucion

```powershell
streamlit run app.py
```

Luego abre la URL local que muestre Streamlit, normalmente:

```text
http://localhost:8501
```

## Uso

1. Pega una o varias URLs de Reels, una por linea.
2. Elige el modelo Whisper.
3. Si Facebook bloquea el acceso, sube un archivo `cookies.txt`.
4. Escribe el requerimiento para IA que quieres asociar con esa extraccion.
5. Procesa los reels y revisa el cuadro de resultados en pantalla.
6. Copia el prompt generado y abre Claude, ChatGPT o Gemini desde los botones de la app.

## Base de datos local

La app crea automaticamente el archivo `extracciones.db` en la carpeta del proyecto. Alli guarda:

- URL procesada
- titulo
- caption
- transcripcion
- likes
- vistas
- modelo Whisper usado
- requerimiento para IA
- tiempo de procesamiento

El historial se puede revisar desde el panel inferior de la app.

## Nota sobre produccion

Para correrlo en un servidor, instala FFmpeg en el sistema, protege el acceso a la app y considera ejecutar Streamlit detras de Nginx o un proxy HTTPS.
