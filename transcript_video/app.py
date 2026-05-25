import os
import re
import sqlite3
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

DB_PATH = Path(__file__).with_name("extracciones.db")
METRICAS_COLUMNAS = {
    "reacciones": "INTEGER",
    "comentarios": "INTEGER",
    "compartidos": "INTEGER",
    "titulo_limpio": "TEXT",
}


st.set_page_config(
    page_title="Extractor de Reels",
    page_icon="🎥",
    layout="wide",
)

st.markdown(
    """
    <style>
    /* ── Layout ── */
    .main .block-container { max-width: 820px; padding-top: 2rem; }

    /* ── Botón primario verde ── */
    div[data-testid="stButton"] > button[kind="primary"] {
        background: #00b386 !important;
        border: none !important;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: .04em;
        height: 2.8rem;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: #009970 !important;
    }

    /* ── Botones de descarga ── */
    div[data-testid="stDownloadButton"] > button {
        border-radius: 8px;
        font-weight: 600;
        font-size: .85rem;
    }

    /* ── Tags de métricas inline ── */
    .metric-tag {
        display: inline-block;
        background: rgba(0,179,134,.12);
        color: #00b386;
        border: 1px solid rgba(0,179,134,.3);
        border-radius: 20px;
        padding: 2px 10px;
        font-size: .82rem;
        font-weight: 600;
        margin: 2px 4px 2px 0;
    }
    .metric-tag span { color: #888; font-weight: 400; margin-right: 3px; }

    /* ── Tarjeta de reel ── */
    .reel-title {
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 2px;
        line-height: 1.4;
    }
    .reel-url { font-size: .75rem; opacity: .5; margin-bottom: .6rem; }

    /* ── Tabs sin borde inferior extra ── */
    div[data-testid="stTabs"] { margin-top: .4rem; }

    /* ── Text areas de solo lectura más limpias ── */
    textarea[disabled] { cursor: text !important; opacity: 1 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def inicializar_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS extracciones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                creado_en TEXT NOT NULL,
                modelo_whisper TEXT NOT NULL,
                requerimiento_ia TEXT,
                url TEXT NOT NULL,
                titulo TEXT,
                caption_texto TEXT,
                transcripcion_audio TEXT,
                likes INTEGER,
                vistas INTEGER,
                duracion_segundos REAL
            )
            """
        )
        columnas_actuales = {
            row[1] for row in conn.execute("PRAGMA table_info(extracciones)").fetchall()
        }
        for columna, tipo in METRICAS_COLUMNAS.items():
            if columna not in columnas_actuales:
                conn.execute(f"ALTER TABLE extracciones ADD COLUMN {columna} {tipo}")
        conn.commit()


def guardar_resultados_db(
    resultados: list[dict],
    batch_id: str,
    modelo_whisper: str,
    requerimiento_ia: str,
) -> None:
    creado_en = datetime.now().isoformat(timespec="seconds")
    filas = [
        (
            batch_id,
            creado_en,
            modelo_whisper,
            requerimiento_ia,
            item["url"],
            item["titulo"],
            item["titulo_limpio"],
            item["caption_texto"],
            item["transcripcion_audio"],
            item["likes"] or 0,
            item["reacciones"] or 0,
            item["vistas"] or 0,
            item.get("comentarios"),
            item.get("compartidos"),
            item.get("duracion_segundos", 0),
        )
        for item in resultados
    ]

    with sqlite3.connect(DB_PATH) as conn:
        conn.executemany(
            """
            INSERT INTO extracciones (
                batch_id,
                creado_en,
                modelo_whisper,
                requerimiento_ia,
                url,
                titulo,
                titulo_limpio,
                caption_texto,
                transcripcion_audio,
                likes,
                reacciones,
                vistas,
                comentarios,
                compartidos,
                duracion_segundos
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            filas,
        )
        conn.commit()


def cargar_historial(limite: int = 20) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            """
            SELECT
                creado_en,
                url,
                COALESCE(titulo_limpio, titulo) AS titulo,
                reacciones,
                vistas,
                modelo_whisper,
                ROUND(duracion_segundos, 2) AS seg
            FROM extracciones
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(limite,),
        )


@st.cache_resource(show_spinner=False)
def cargar_modelo(nombre_modelo: str):
    try:
        import whisper
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Falta instalar openai-whisper en este entorno. "
            "Ejecuta: python -m pip install --no-cache-dir openai-whisper"
        ) from exc

    return whisper.load_model(nombre_modelo)


def normalizar_urls(texto_urls: str) -> list[str]:
    urls = []
    for linea in texto_urls.splitlines():
        url = linea.strip()
        if url:
            urls.append(url)
    return urls


def convertir_numero_compacto(valor: str, sufijo: str | None = None) -> int:
    numero = float(valor.replace(",", "."))
    multiplicadores = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
    return int(numero * multiplicadores.get((sufijo or "").upper(), 1))


def extraer_metricas_desde_titulo(titulo: str) -> dict:
    metricas = {}
    patron = re.compile(
        r"(\d+(?:[.,]\d+)?)\s*([KMB]?)\s+"
        r"(views?|visualizaciones|reactions?|reacciones|likes?|me gusta)",
        re.IGNORECASE,
    )

    for numero, sufijo, etiqueta in patron.findall(titulo or ""):
        valor = convertir_numero_compacto(numero, sufijo)
        etiqueta_normalizada = etiqueta.lower()

        if etiqueta_normalizada in {"view", "views", "visualizaciones"}:
            metricas["vistas"] = valor
        elif etiqueta_normalizada in {
            "reaction",
            "reactions",
            "reacciones",
            "like",
            "likes",
            "me gusta",
        }:
            metricas["reacciones"] = valor

    return metricas


def limpiar_titulo_facebook(titulo: str, caption: str) -> str:
    if "|" in titulo:
        return titulo.split("|", 1)[1].strip()
    if caption and caption in titulo:
        return caption
    return titulo or "Sin titulo"


def primer_entero(*valores):
    for valor in valores:
        if valor is not None:
            try:
                return int(valor)
            except (TypeError, ValueError):
                continue
    return None


def extraer_y_transcribir_reel(
    url_reel: str,
    modelo,
    cookies_file: str | None = None,
) -> dict:
    import yt_dlp

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        audio_base = temp_path / "audio_temporal"
        archivo_audio = temp_path / "audio_temporal.mp3"

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": str(audio_base),
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ],
            "quiet": True,
            "no_warnings": True,
        }

        if cookies_file:
            ydl_opts["cookiefile"] = cookies_file

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url_reel, download=True)

        if not archivo_audio.exists():
            candidatos = list(temp_path.glob("*.mp3"))
            if not candidatos:
                raise FileNotFoundError("No se encontro el archivo MP3 generado por yt-dlp.")
            archivo_audio = candidatos[0]

        resultado_ia = modelo.transcribe(str(archivo_audio), fp16=False)
        titulo = info.get("title", "Sin titulo")
        caption = info.get("description", "Sin descripcion")
        metricas_titulo = extraer_metricas_desde_titulo(titulo)
        reacciones = primer_entero(
            metricas_titulo.get("reacciones"),
            info.get("like_count"),
            info.get("reactions"),
            info.get("reaction_count"),
        )
        vistas = primer_entero(metricas_titulo.get("vistas"), info.get("view_count"))
        comentarios = primer_entero(info.get("comment_count"), info.get("comments"))
        compartidos = primer_entero(info.get("repost_count"), info.get("share_count"))

        return {
            "url": url_reel,
            "titulo": titulo,
            "titulo_limpio": limpiar_titulo_facebook(titulo, caption),
            "caption_texto": caption,
            "transcripcion_audio": resultado_ia.get("text", "").strip(),
            "likes": info.get("like_count", 0),
            "reacciones": reacciones,
            "vistas": vistas,
            "comentarios": comentarios,
            "compartidos": compartidos,
        }


def guardar_cookies_temporal(cookies_subidas) -> str | None:
    if cookies_subidas is None:
        return None

    suffix = Path(cookies_subidas.name).suffix or ".txt"
    archivo = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    archivo.write(cookies_subidas.getbuffer())
    archivo.close()
    return archivo.name


def limpiar_archivo_temporal(ruta: str | None) -> None:
    if ruta and os.path.exists(ruta):
        os.remove(ruta)


def _texto_completo_reel(item: dict) -> str:
    """Genera un bloque de texto descargable para un reel."""
    titulo = item.get("titulo_limpio") or item.get("titulo", "")
    metricas = []
    for clave, etiqueta in [("reacciones", "Reacciones"), ("vistas", "Vistas"),
                             ("comentarios", "Comentarios"), ("compartidos", "Compartidos")]:
        val = item.get(clave)
        if val is not None:
            metricas.append(f"{etiqueta}: {val}")
    lineas = [
        f"URL: {item['url']}",
        f"Titulo: {titulo}",
        *metricas,
        "",
        "--- CAPTION ---",
        item.get("caption_texto") or "Sin descripcion",
        "",
        "--- TRANSCRIPCION ---",
        item.get("transcripcion_audio") or "Sin transcripcion",
    ]
    return "\n".join(lineas)


def _tags_metricas(item: dict) -> str:
    """Genera HTML con badges solo para métricas con valor real."""
    definiciones = [
        ("reacciones", "❤️ Reacciones"),
        ("vistas",     "👁 Vistas"),
        ("comentarios","💬 Comentarios"),
        ("compartidos","↗ Compartidos"),
    ]
    tags = []
    for clave, etiqueta in definiciones:
        val = item.get(clave)
        if val is not None:
            tags.append(f'<span class="metric-tag"><span>{etiqueta}</span>{val:,}</span>')
    return "".join(tags) if tags else '<span style="opacity:.4;font-size:.8rem">Sin métricas disponibles</span>'


def _boton_copiar_js(texto: str, key: str = "") -> None:
    """Renderiza un botón que copia `texto` al portapapeles sin recargar la página."""
    import json
    import streamlit.components.v1 as components

    texto_js = json.dumps(texto)
    components.html(
        f"""
        <style>
          body {{ margin:0; }}
          button {{
            padding: 5px 14px;
            border-radius: 7px;
            border: 1.5px solid #444;
            background: transparent;
            color: #ccc;
            font-size: 12.5px;
            font-weight: 600;
            cursor: pointer;
            transition: all .15s;
          }}
          button:hover {{ border-color:#00b386; color:#00b386; }}
          #ok {{ display:none; color:#00b386; font-size:12px;
                 margin-left:8px; vertical-align:middle; }}
        </style>
        <button onclick="copiar()">📋 Copiar texto</button>
        <span id="ok">✓ Copiado</span>
        <script>
          function copiar() {{
            var ta = document.createElement('textarea');
            ta.value = {texto_js};
            ta.style.cssText = 'position:fixed;opacity:0';
            document.body.appendChild(ta);
            ta.focus(); ta.select();
            document.execCommand('copy');
            document.body.removeChild(ta);
            var ok = document.getElementById('ok');
            ok.style.display = 'inline';
            setTimeout(function(){{ ok.style.display='none'; }}, 2000);
          }}
        </script>
        """,
        height=36,
    )


def mostrar_resultados(resultados: list[dict]) -> None:
    for indice, item in enumerate(resultados, start=1):
        with st.container(border=True):
            titulo = item.get("titulo_limpio") or item["titulo"]
            titulo_corto = (titulo[:80] + "…") if len(titulo) > 80 else titulo

            st.markdown(
                f'<div class="reel-title">🎬 {titulo_corto}</div>'
                f'<div class="reel-url">{item["url"]}</div>',
                unsafe_allow_html=True,
            )

            # Métricas como tags inline (solo las que tienen datos)
            st.markdown(_tags_metricas(item), unsafe_allow_html=True)

            # Tiempo de procesamiento y modelo usado
            duracion = item.get("duracion_segundos", 0)
            modelo_usado = item.get("modelo_whisper", "—")
            st.caption(f"⏱ Procesado en {duracion:.1f}s · Whisper model: **{modelo_usado}**")

            transcripcion = item.get("transcripcion_audio") or "Sin transcripcion"
            caption = item.get("caption_texto") or "Sin descripcion"
            nombre_archivo = re.sub(r"[^\w\-]", "_", titulo)[:60] or f"reel_{indice}"

            # Tabs: Transcripción / Caption
            tab_tx, tab_cap = st.tabs(["📝 Transcripción", "📋 Caption"])

            with tab_tx:
                st.text_area(
                    "transcripcion",
                    value=transcripcion,
                    height=200,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"tx_{indice}",
                )
                col_copy, col_dl = st.columns([1, 1])
                with col_copy:
                    _boton_copiar_js(transcripcion, key=f"copy_tx_{indice}")
                with col_dl:
                    st.download_button(
                        label="⬇ Descargar TXT",
                        data=_texto_completo_reel(item).encode("utf-8"),
                        file_name=f"{nombre_archivo}.txt",
                        mime="text/plain",
                        key=f"dl_txt_{indice}",
                    )

            with tab_cap:
                st.text_area(
                    "caption",
                    value=caption,
                    height=200,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"cap_{indice}",
                )
                _boton_copiar_js(caption, key=f"copy_cap_{indice}")


def construir_prompt_ia(resultados: list[dict], requerimiento_ia: str) -> str:
    partes = [
        "Actua como estratega de contenido y analiza estas extracciones de Reels.",
        "",
        f"Objetivo del analisis: {requerimiento_ia or 'Sintetizar el contenido y proponer ideas accionables.'}",
        "",
    ]

    for indice, item in enumerate(resultados, start=1):
        partes.extend(
            [
                f"REEL {indice}",
                f"URL: {item['url']}",
                f"Titulo: {item.get('titulo_limpio') or item['titulo']}",
                f"Reacciones: {item.get('reacciones') or 'N/D'}",
                f"Vistas: {item.get('vistas') or 'N/D'}",
                f"Comentarios: {item.get('comentarios') or 'N/D'}",
                f"Compartidos: {item.get('compartidos') or 'N/D'}",
                f"Caption: {item['caption_texto'] or 'Sin descripcion'}",
                f"Transcripcion: {item['transcripcion_audio'] or 'Sin transcripcion'}",
                "",
            ]
        )

    partes.extend(
        [
            "Entrega:",
            "1. Resumen ejecutivo.",
            "2. Ideas principales.",
            "3. Angulos de contenido reutilizables.",
            "4. Hooks para nuevos videos.",
            "5. Recomendaciones concretas.",
        ]
    )
    return "\n".join(partes)


def mostrar_bloque_ia(resultados: list[dict], requerimiento_ia: str) -> None:
    import json
    import streamlit.components.v1 as components

    prompt = construir_prompt_ia(resultados, requerimiento_ia)
    chars = len(prompt)
    prompt_js = json.dumps(prompt)

    st.markdown("---")
    st.markdown(
        f"**✦ Analizar con IA** &nbsp;·&nbsp; "
        f"<span style='opacity:.5;font-size:.85rem'>Prompt listo · {chars:,} caracteres</span>",
        unsafe_allow_html=True,
    )
    st.caption("Al hacer clic el prompt se copia automáticamente — solo pega con Ctrl+V cuando se abra la pestaña.")

    components.html(
        f"""
        <style>
          * {{ box-sizing: border-box; }}
          body {{ margin: 0; font-family: -apple-system, sans-serif; }}
          .btn-row {{ display: flex; gap: 8px; }}
          button {{
            flex: 1;
            padding: 9px 4px;
            border-radius: 8px;
            border: 1.5px solid #444;
            background: transparent;
            color: #ddd;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            transition: all .15s;
          }}
          button:hover {{ border-color: #00b386; color: #00b386; background: rgba(0,179,134,.07); }}
          #msg {{
            margin-top: 6px;
            font-size: 11.5px;
            color: #00b386;
            min-height: 16px;
            text-align: center;
          }}
        </style>
        <div class="btn-row">
          <button onclick="abrir('https://chatgpt.com/')">💬 ChatGPT</button>
          <button onclick="abrir('https://claude.ai/new')">✦ Claude</button>
          <button onclick="abrir('https://gemini.google.com/app')">✦ Gemini</button>
        </div>
        <div id="msg"></div>
        <script>
          var PROMPT = {prompt_js};
          function abrir(url) {{
            var ta = document.createElement('textarea');
            ta.value = PROMPT;
            ta.style.cssText = 'position:fixed;opacity:0;top:0;left:0';
            document.body.appendChild(ta);
            ta.focus(); ta.select();
            var ok = document.execCommand('copy');
            document.body.removeChild(ta);
            document.getElementById('msg').textContent = ok
              ? '✓ Copiado — pega con Ctrl+V en la pestaña que se abre'
              : 'Pestaña abierta — copia el prompt manualmente si es necesario';
            window.open(url, '_blank');
          }}
        </script>
        """,
        height=80,
    )


inicializar_db()

with st.sidebar:
    st.markdown("### ⚙️ Configuración")
    modelo_whisper = st.selectbox(
        "Modelo Whisper",
        ["base", "small", "medium", "large"],
        index=0,
        help="Más grande = mejor transcripción, pero tarda más.",
    )
    st.divider()
    cookies_subidas = st.file_uploader(
        "🍪 Cookies de Facebook (opcional)",
        type=["txt"],
        help="Solo necesario si Facebook bloquea la descarga por requerir sesión. Exporta un cookies.txt desde tu navegador.",
    )
    st.divider()
    st.caption(f"Base: {DB_PATH.name}")

# ── Session state ────────────────────────────────────────────────────────────
if "resultado" not in st.session_state:
    st.session_state.resultado = None   # dict con los datos del último reel
    st.session_state.error_ultimo = None

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("## 🎥 Extractor de Reels")
st.caption("Pega la URL de un Reel de Facebook · Whisper transcribe el audio · Copia o descarga el texto")

url_input = st.text_input(
    "URL del Reel",
    placeholder="https://www.facebook.com/reel/1527455752100507",
    label_visibility="visible",
)

col_accion, col_estado = st.columns([1, 3])
procesar = col_accion.button("PROCESAR", type="primary", use_container_width=True)
estado = col_estado.empty()

if procesar:
    url = url_input.strip()

    if not url:
        st.warning("Pega una URL para continuar.")
        st.stop()

    # Limpiar resultado anterior mientras se procesa
    st.session_state.resultado = None
    st.session_state.error_ultimo = None

    cookies_file = guardar_cookies_temporal(cookies_subidas)
    batch_id = str(uuid.uuid4())

    try:
        inicio_total = time.perf_counter()

        try:
            with st.spinner(f"Cargando modelo Whisper '{modelo_whisper}'..."):
                modelo = cargar_modelo(modelo_whisper)
        except RuntimeError as exc:
            st.error(str(exc))
            st.stop()

        estado.info(f"Procesando: {url}")
        tiempo_placeholder = st.empty()
        inicio_reel = time.perf_counter()

        try:
            data = extraer_y_transcribir_reel(url, modelo, cookies_file)
            data["duracion_segundos"] = time.perf_counter() - inicio_reel
            data["modelo_whisper"] = modelo_whisper
            guardar_resultados_db([data], batch_id, modelo_whisper, "")
            st.session_state.resultado = data
            duracion_total = time.perf_counter() - inicio_total
            estado.success(f"✓ Reel procesado · {duracion_total:.0f}s")
        except Exception as exc:
            st.session_state.error_ultimo = str(exc)

        tiempo_placeholder.empty()

    finally:
        limpiar_archivo_temporal(cookies_file)

# ── Mostrar error si hubo ─────────────────────────────────────────────────────
if st.session_state.get("error_ultimo"):
    st.error(f"No se pudo procesar el reel: {st.session_state.error_ultimo}")

# ── Mostrar resultado (persiste aunque se pulse Descargar) ───────────────────
if st.session_state.get("resultado"):
    mostrar_resultados([st.session_state.resultado])

st.divider()
with st.expander("🗂 Historial reciente"):
    historial = cargar_historial()
    if historial.empty:
        st.caption("Todavía no hay extracciones guardadas.")
    else:
        st.dataframe(
            historial,
            use_container_width=True,
            hide_index=True,
            column_config={
                "url": st.column_config.LinkColumn("URL"),
                "seg": st.column_config.NumberColumn("Seg.", format="%.1f"),
            },
        )
