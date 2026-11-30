"""Genera el informe final en PDF (portada institucional, índice, introducción, metodología,
resultados, conclusiones y enlace al repositorio). Todas las figuras y tablas se numeran.

Lee las métricas guardadas en resultados/metricas/*.json y las figuras de resultados/figuras/.
"""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from . import config as C
from .utils import cargar_metricas

ANCHO = letter[0] - 5 * cm
AZUL = colors.HexColor("#1f3b5c")
GRIS = colors.HexColor("#f0f3f6")


# ----------------------------------------------------------------------------- fuentes
def _registrar_fuentes():
    rutas = {"Base": "arial.ttf", "Base-Bold": "arialbd.ttf", "Base-Italic": "ariali.ttf", "Base-BoldItalic": "arialbi.ttf"}
    carpetas = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/msttcorefonts"), Path("/Library/Fonts")]
    for carpeta in carpetas:
        if all((carpeta / f).exists() for f in rutas.values()):
            for nombre, f in rutas.items():
                pdfmetrics.registerFont(TTFont(nombre, str(carpeta / f)))
            pdfmetrics.registerFontFamily("Base", normal="Base", bold="Base-Bold", italic="Base-Italic", boldItalic="Base-BoldItalic")
            return "Base", "Base-Bold"
    return "Helvetica", "Helvetica-Bold"


FUENTE, FUENTE_B = _registrar_fuentes()
_ss = getSampleStyleSheet()
E = {
    "cuerpo": ParagraphStyle("cuerpo", parent=_ss["BodyText"], fontName=FUENTE, fontSize=10.5, leading=15, alignment=TA_JUSTIFY, spaceAfter=6),
    "h1": ParagraphStyle("h1", parent=_ss["Heading1"], fontName=FUENTE_B, fontSize=16, leading=20, textColor=AZUL, spaceBefore=6, spaceAfter=10),
    "h2": ParagraphStyle("h2", parent=_ss["Heading2"], fontName=FUENTE_B, fontSize=13, leading=17, textColor=AZUL, spaceBefore=10, spaceAfter=6),
    "h3": ParagraphStyle("h3", parent=_ss["Heading3"], fontName=FUENTE_B, fontSize=11, leading=14, textColor=colors.black, spaceBefore=8, spaceAfter=4),
    "pie": ParagraphStyle("pie", fontName=FUENTE, fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#333333"), spaceAfter=10),
    "pie_tabla": ParagraphStyle("pie_tabla", fontName=FUENTE_B, fontSize=9, leading=11, alignment=TA_CENTER, spaceBefore=6, spaceAfter=4),
    "celda": ParagraphStyle("celda", fontName=FUENTE, fontSize=7.8, leading=9.5),
    "celda_b": ParagraphStyle("celda_b", fontName=FUENTE_B, fontSize=7.8, leading=9.5, textColor=colors.white),
    "portada": ParagraphStyle("portada", fontName=FUENTE_B, fontSize=15, leading=20, alignment=TA_CENTER, spaceAfter=6),
    "portada_s": ParagraphStyle("portada_s", fontName=FUENTE, fontSize=12, leading=17, alignment=TA_CENTER, spaceAfter=4),
    "respuesta": ParagraphStyle("respuesta", fontName=FUENTE, fontSize=10.5, leading=15, alignment=TA_JUSTIFY, backColor=GRIS,
                                borderColor=AZUL, borderWidth=0.6, borderPadding=7, spaceBefore=6, spaceAfter=12, leftIndent=4, rightIndent=4),
    "toc1": ParagraphStyle("toc1", fontName=FUENTE_B, fontSize=11, leading=16, leftIndent=10),
    "toc2": ParagraphStyle("toc2", fontName=FUENTE, fontSize=10, leading=14, leftIndent=28),
}


# ----------------------------------------------------------------------------- documento
class Documento(SimpleDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            nivel = 0 if f.style.name == "h1" else 1
            clave = f"sec{id(f)}"
            self.canv.bookmarkPage(clave)
            self.canv.addOutlineEntry(f.getPlainText(), clave, level=nivel)
            self.notify("TOCEntry", (nivel, f.getPlainText(), self.page, clave))


def _encabezado(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont(FUENTE, 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(2.5 * cm, letter[1] - 1.5 * cm, f"{C.ASIGNATURA} - Proyecto Parcial 2")
    canvas.drawRightString(letter[0] - 2.5 * cm, 1.4 * cm, f"Página {doc.page}")
    canvas.setStrokeColor(AZUL)
    canvas.setLineWidth(0.5)
    canvas.line(2.5 * cm, letter[1] - 1.6 * cm, letter[0] - 2.5 * cm, letter[1] - 1.6 * cm)
    canvas.restoreState()


class Informe:
    def __init__(self):
        self.h = []
        self.n_fig = 0
        self.n_tab = 0
        self.manifiesto = {}
        for etapa in ("fase2", "fraude", "churn", "red"):
            ruta = C.DIR_FIGURAS / f"manifiesto_{etapa}.json"
            if ruta.exists():
                for m in json.loads(ruta.read_text(encoding="utf-8")):
                    self.manifiesto[m["archivo"].removesuffix(".png")] = m
        self.usadas = set()

    def p(self, texto, estilo="cuerpo"):
        self.h.append(Paragraph(texto, E[estilo]))

    def h1(self, t):
        self.h.append(Paragraph(t, E["h1"]))

    def h2(self, t):
        self.h.append(Paragraph(t, E["h2"]))

    def h3(self, t):
        self.h.append(Paragraph(t, E["h3"]))

    def respuesta(self, t):
        self.h.append(Paragraph(f"<b>Respuesta.</b> {t}", E["respuesta"]))

    def fig(self, clave, ancho=ANCHO) -> int:
        m = self.manifiesto[clave]
        self.usadas.add(clave)
        ruta = C.DIR_FIGURAS / m["archivo"]
        img = Image(str(ruta))
        escala = min(ancho / img.imageWidth, (17 * cm) / img.imageHeight)
        img.drawWidth, img.drawHeight = img.imageWidth * escala, img.imageHeight * escala
        self.n_fig += 1
        texto = f"<b>Figura {self.n_fig}.</b> {m['titulo']}."
        if m.get("descripcion"):
            texto += f" {m['descripcion']}"
        self.h.append(KeepTogether([Spacer(1, 4), img, Paragraph(texto, E["pie"])]))
        return self.n_fig

    def tabla(self, df: pd.DataFrame, titulo: str, anchos=None, fmt=None) -> int:
        self.n_tab += 1
        fmt = fmt or {}
        enc = [Paragraph(str(c), E["celda_b"]) for c in df.columns]
        filas = [enc]
        for r in df.astype(object).to_dict(orient="records"):
            fila = []
            for c in df.columns:
                v = r[c]
                if c in fmt:
                    v = fmt[c](v)
                elif isinstance(v, float):
                    v = f"{v:,.4f}" if abs(v) < 10 else f"{v:,.1f}"
                elif isinstance(v, (int,)) and not isinstance(v, bool):
                    v = f"{v:,}"
                fila.append(Paragraph(str(v), E["celda"]))
            filas.append(fila)
        t = Table(filas, colWidths=anchos, repeatRows=1, hAlign="CENTER")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), AZUL),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GRIS]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c2cc")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        self.h.append(KeepTogether([Paragraph(f"Tabla {self.n_tab}. {titulo}", E["pie_tabla"]), t, Spacer(1, 10)]))
        return self.n_tab

    def salto(self):
        self.h.append(PageBreak())


# ----------------------------------------------------------------------------- formato
def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def num(x, d=4):
    return f"{x:.{d}f}"


def miles(x):
    return f"{int(x):,}"


# ----------------------------------------------------------------------------- secciones
def portada(R: Informe):
    h = R.h
    h.append(Spacer(1, 0.5 * cm))
    if C.LOGO.exists():
        img = Image(str(C.LOGO))
        esc = 4 * cm / img.imageHeight
        img.drawWidth, img.drawHeight = img.imageWidth * esc, 4 * cm
        h.append(img)
        h.append(Spacer(1, 0.5 * cm))
    h.append(Paragraph(C.INSTITUCION.upper(), E["portada"]))
    h.append(Paragraph(C.DIVISION, E["portada_s"]))
    h.append(Paragraph(C.CARRERA, E["portada_s"]))
    h.append(Spacer(1, 1.6 * cm))
    h.append(Paragraph("MEMORIA DEL PROYECTO PARCIAL 2", ParagraphStyle("x", parent=E["portada"], fontSize=18, leading=24, textColor=AZUL)))
    h.append(Spacer(1, 0.3 * cm))
    h.append(Paragraph(C.TITULO_INFORME, ParagraphStyle("y", parent=E["portada_s"], fontName=FUENTE_B, fontSize=13, leading=18)))
    h.append(Spacer(1, 0.4 * cm))
    h.append(Paragraph(f"Asignatura: {C.ASIGNATURA}", E["portada_s"]))
    h.append(Spacer(1, 1.6 * cm))
    h.append(Paragraph("PRESENTA:", E["portada_s"]))
    for a in C.ALUMNOS:
        h.append(Paragraph(f"<b>{a}</b>", E["portada_s"]))
    h.append(Paragraph(f"Matrícula: {C.MATRICULA}", E["portada_s"]))
    h.append(Paragraph(f"Grupo: {C.GRUPO}", E["portada_s"]))
    h.append(Spacer(1, 1.2 * cm))
    h.append(Paragraph("DOCENTE:", E["portada_s"]))
    h.append(Paragraph(f"<b>{C.DOCENTE}</b>", E["portada_s"]))
    h.append(Spacer(1, 1.6 * cm))
    h.append(Paragraph(f'Repositorio: <link href="{C.REPOSITORIO}"><u>{C.REPOSITORIO}</u></link>', E["portada_s"]))
    h.append(Spacer(1, 0.6 * cm))
    h.append(Paragraph(C.LUGAR_FECHA, E["portada_s"]))
    R.salto()


def indice(R: Informe):
    R.h.append(Paragraph("Índice", ParagraphStyle("ix", parent=E["h1"])))
    toc = TableOfContents()
    toc.levelStyles = [E["toc1"], E["toc2"]]
    toc.dotsMinLevel = 0
    R.h.append(toc)
    R.salto()


def introduccion(R: Informe, etl):
    R.h1("1. Introducción")
    R.p("La extracción de conocimiento en bases de datos (KDD) comprende el proceso completo que va desde la "
        "obtención de los datos en bruto hasta la generación de modelos capaces de responder preguntas de negocio. "
        "En este proyecto se aplica dicho proceso a tres bases de datos relacionales SQLite que representan "
        "problemas reales de clasificación en distintos dominios:")
    R.p(f"&bull; <b>fintech_fraud.db</b>: detección de fraude financiero en tiempo real sobre "
        f"{miles(etl['fraude']['transacciones']['filas_originales'])} transacciones con tarjeta, "
        f"{miles(etl['fraude']['clientes']['filas_originales'])} registros de clientes y "
        f"{miles(etl['fraude']['comercios']['filas_originales'])} de comercios.<br/>"
        f"&bull; <b>ecommerce_churn_ltv.db</b>: predicción del riesgo de abandono (<i>churn</i>) de "
        f"{miles(etl['churn']['usuarios']['filas_originales'])} usuarios a partir de "
        f"{miles(etl['churn']['sesiones_web']['filas_originales'])} sesiones web y "
        f"{miles(etl['churn']['ordenes_compra']['filas_originales'])} órdenes de compra.<br/>"
        f"&bull; <b>smart_grid_energy.db</b>: estabilidad de la red eléctrica a partir de "
        f"{miles(etl['red']['lecturas_medidores']['filas_originales'])} lecturas de medidores de "
        f"{etl['red']['subestaciones']['filas_originales']} subestaciones inteligentes y "
        f"{miles(etl['red']['telemetria_clima']['filas_originales'])} registros de telemetría climática.")
    R.p("El trabajo se organiza en tres fases: (1) ETL, en la que se extraen, limpian e integran las tablas; "
        "(2) caracterización de variables, con estadística descriptiva y análisis exploratorio; y (3) entrenamiento, "
        "épocas y resultados, en la que se comparan tres familias de modelos —Regresión Logística, XGBoost y una "
        "Red Neuronal entrenada con <i>backpropagation</i>— bajo los criterios de convergencia establecidos, para "
        "responder nueve preguntas analíticas (tres por base de datos).")
    R.h2("1.1 Objetivo general")
    R.p("Construir un flujo reproducible de extracción de conocimiento en Python que transforme datos crudos con "
        "problemas de calidad en modelos predictivos evaluados, y utilizar dichos modelos para responder preguntas "
        "operativas sobre fraude, abandono de clientes y sobrecarga de la red eléctrica.")
    R.h2("1.2 Objetivos específicos")
    R.p("&bull; Detectar y corregir los problemas de calidad de cada base (duplicados, valores centinela, "
        "categorías inconsistentes, tipos incorrectos y nulos).<br/>"
        "&bull; Caracterizar estadísticamente las variables y su relación con cada variable objetivo.<br/>"
        "&bull; Entrenar y comparar Regresión Logística (150-300 iteraciones), XGBoost (techo de 1,000 árboles, "
        "learning_rate = 0.05) y Red Neuronal (mínimo 50 épocas hasta encontrar el óptimo).<br/>"
        "&bull; Responder las preguntas analíticas con evidencia cuantitativa y gráficas numeradas.")
    R.h2("1.3 Herramientas")
    R.p("Python 3.13 con pandas y pyarrow (ETL), scikit-learn (Regresión Logística, Red Neuronal MLP, PCA y "
        "métricas), XGBoost (árboles de gradiente), SciPy (pruebas estadísticas), matplotlib (gráficas) y "
        "ReportLab (generación de este documento). Todo el código está disponible en el repositorio del proyecto "
        "(sección 7).")


def metodologia(R: Informe, etl):
    R.salto()
    R.h1("2. Fase 1: ETL (Extracción, Transformación y Carga)")
    R.p("<b>Extracción.</b> Cada tabla se leyó completa desde SQLite con <i>pandas.read_sql</i>. Antes de "
        "transformar, se realizó un perfilado de calidad (conteo de nulos, identificadores repetidos, valores "
        "distintos de cada categoría y estadísticos de rango) que reveló los siguientes problemas, comunes a las tres bases:")
    R.p("&bull; <b>Duplicados:</b> filas repetidas con el mismo identificador (p. ej. 84,000 transacciones y "
        "90,000 lecturas de medidores).<br/>"
        "&bull; <b>Valores centinela:</b> -999, -50 y 999999.9 en columnas numéricas (montos, voltajes, "
        "temperaturas, edades, calificaciones), que representan errores de captura y distorsionan medias y desviaciones.<br/>"
        "&bull; <b>Categorías inconsistentes:</b> el mismo valor escrito con espacios y minúsculas "
        "(\"&nbsp;&nbsp;masivo&nbsp;\" frente a \"Masivo\").<br/>"
        "&bull; <b>Tipos incorrectos:</b> el voltaje se almacena como texto y en ocasiones incluye la unidad (\"221.4 V\").<br/>"
        "&bull; <b>Valores nulos</b> en aproximadamente 6% de los registros de varias columnas.")
    R.p("<b>Transformación.</b> Se eliminaron duplicados conservando la primera aparición; los valores fuera del "
        "rango físico o lógico de cada variable (incluidos los centinelas) se convirtieron en nulos; las categorías se "
        "normalizaron a su forma canónica y los nulos categóricos se etiquetaron como \"Desconocido\". Los nulos numéricos "
        "se imputan con la mediana <b>calculada solo en el conjunto de entrenamiento</b> dentro de un <i>pipeline</i> de "
        "scikit-learn, para evitar fuga de información.")
    filas = []
    for base, d in etl.items():
        for tabla, v in d.items():
            if tabla == "integrado":
                continue
            filas.append({"Base": base, "Tabla": tabla, "Filas originales": v["filas_originales"],
                          "Duplicados eliminados": v["duplicados_eliminados"],
                          "Valores inválidos -> nulo": sum(v["valores_fuera_de_rango_a_nulo"].values()),
                          "Categorías corregidas": sum(v["categorias_corregidas"].values()),
                          "Filas finales": v["filas_finales"]})
    R.tabla(pd.DataFrame(filas), "Resumen de la limpieza realizada en la fase ETL por tabla",
            anchos=[2.3 * cm, 3.2 * cm, 2.1 * cm, 2.1 * cm, 2.3 * cm, 2.1 * cm, 2.1 * cm])
    R.p("<b>Integración e ingeniería de variables.</b>")
    R.p("&bull; <b>Fraude:</b> se unieron transacciones, clientes y comercios. A partir del <i>timestamp</i> se derivaron "
        "hora, día de la semana, mes, indicador de madrugada (01:00-05:59) y fin de semana; además, variables de "
        "comportamiento sin uso de la etiqueta: número de transacciones del cliente, monto medio del cliente, razón "
        "monto/monto medio, minutos desde la transacción previa del mismo cliente, volumen del comercio y un indicador "
        "de MCC de alto riesgo (Cripto, Gaming, Electrónica).<br/>"
        "&bull; <b>Abandono:</b> sesiones y órdenes se agregaron por usuario: número de sesiones, "
        "<i>duracion_promedio_sesion</i>, páginas promedio, <i>tasa_rebote</i>, sistema operativo principal, número de "
        "órdenes, gasto total, ticket promedio, <i>dias_envio</i> (promedio y máximo), <i>tasa_devoluciones</i> y "
        "calificación promedio.<br/>"
        f"&bull; <b>Red eléctrica:</b> las lecturas se unieron con el catálogo de subestaciones (zona oficial, capacidad, "
        f"año de instalación) y con el clima promedio de la misma zona y hora. Como la base no incluye una etiqueta de "
        f"estado, se construyó la variable objetivo a partir del consumo: {etl['red']['integrado']['definicion_objetivo']}. "
        f"El consumo se excluye de las variables de entrada para no filtrar la respuesta al modelo.")
    R.p("<b>Carga.</b> Los tres conjuntos integrados se guardaron en formato Parquet (carpeta <i>data_limpia/</i>): "
        f"{miles(etl['fraude']['integrado']['filas'])} transacciones, {miles(etl['churn']['integrado']['filas'])} "
        f"usuarios y {miles(etl['red']['integrado']['filas'])} lecturas.")


def fase2(R: Informe, f2):
    R.salto()
    R.h1("3. Fase 2: Caracterización de variables")
    R.p("Para cada base se calcularon estadísticos descriptivos (media, desviación, cuartiles, porcentaje de nulos y "
        "asimetría) sobre los datos ya limpios, la distribución de la variable objetivo, la relación de cada variable "
        "con el objetivo y la matriz de correlación de Spearman (robusta a asimetrías y relaciones monótonas no lineales). "
        "Las tablas completas se encuentran en <i>resultados/tablas/</i> del repositorio.")
    # --- fraude
    R.h2("3.1 Detección de fraude")
    fr = f2["fraude"]
    desc = pd.DataFrame(fr["descriptiva"])[["variable", "mean", "std", "min", "50%", "max", "nulos_%", "asimetria"]]
    desc.columns = ["Variable", "Media", "Desv. est.", "Mín.", "Mediana", "Máx.", "% nulos", "Asimetría"]
    R.tabla(desc, "Estadística descriptiva de las variables numéricas de fraude (datos limpios)")
    n1 = R.fig("fase2_fraude_distribuciones")
    n2 = R.fig("fase2_fraude_categoricas")
    R.p(f"La base está fuertemente desbalanceada: solo el {pct(fr['tasa_fraude'], 2)} de las "
        f"{miles(fr['n'])} transacciones está etiquetado como fraude (Figura {n1}). El monto presenta una asimetría "
        "positiva extrema, por lo que se modela en escala logarítmica. Las señales más claras son el horario de "
        "madrugada (01:00-05:59), donde la tasa de fraude prácticamente se duplica, y los intentos de PIN fallidos, "
        f"cuya tasa de fraude crece de forma monótona con cada intento (Figura {n2}). En cambio, la categoría MCC por "
        "sí sola casi no cambia la tasa de fraude; si aporta algo, tendría que ser en combinación con otras variables (pregunta A2).")
    n3 = R.fig("fase2_fraude_correlacion")
    c = fr["corr_con_objetivo"]
    top = sorted(c.items(), key=lambda kv: -abs(kv[1]))[:4]
    R.p(f"En la matriz de correlación (Figura {n3}) las asociaciones lineales con <i>is_fraud</i> son débiles; las "
        "mayores en valor absoluto son " + ", ".join(f"{k} ({v:+.3f})" for k, v in top) +
        ". Correlaciones tan bajas anticipan una separabilidad limitada entre transacciones legítimas y fraudulentas; en "
        "la pregunta A2 se evalúa si las combinaciones no lineales de variables aportan señal adicional.")
    # --- churn
    R.h2("3.2 Abandono de clientes")
    ch = f2["churn"]
    d = ch["distribucion"]
    tot = sum(d.values())
    n1 = R.fig("fase2_churn_clases")
    R.p(f"La variable <i>riesgo_abandono</i> tiene tres clases: Riesgo Bajo ({pct(d['0'] / tot)}), Riesgo Medio "
        f"({pct(d['1'] / tot)}) y Riesgo Alto ({pct(d['2'] / tot)}) (Figura {n1}). La composición por canal de "
        "adquisición es muy similar entre canales, por lo que el canal por sí mismo no determina el riesgo.")
    med = pd.DataFrame(ch["medias_por_clase"])
    R.tabla(med, "Media de cada variable agregada por nivel de riesgo de abandono", anchos=[5 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm])
    n2 = R.fig("fase2_churn_boxplots")
    R.p(f"La Tabla {R.n_tab} y la Figura {n2} muestran gradientes claros entre clases: al aumentar el riesgo crecen la "
        "tasa de rebote, los días de envío y la tasa de devoluciones, mientras disminuyen la duración de sesión, las "
        "páginas vistas, la calificación promedio y la proporción de suscriptores Prime. El número de sesiones y de "
        "órdenes es prácticamente idéntico entre clases: lo que distingue al cliente en riesgo es la <i>calidad</i> de "
        "su experiencia, no la cantidad de interacciones.")
    n3 = R.fig("fase2_churn_correlacion")
    c = ch["corr_con_objetivo"]
    top = sorted(c.items(), key=lambda kv: -abs(kv[1]))[:5]
    R.p(f"Las correlaciones de Spearman más fuertes con el riesgo (Figura {n3}) son " +
        ", ".join(f"{k} ({v:+.3f})" for k, v in top) + ".")
    # --- red
    R.h2("3.3 Estabilidad de la red eléctrica")
    rd = f2["red"]
    d = rd["distribucion"]
    tot = sum(d.values())
    n1 = R.fig("fase2_red_distribuciones")
    R.p(f"El consumo por lectura tiene una distribución aproximadamente normal con cola derecha. Con los umbrales "
        f"definidos, el {pct(d['0'] / tot)} de las lecturas es carga nominal, el {pct(d['1'] / tot)} carga elevada y el "
        f"{pct(d['2'] / tot)} sobrecarga crítica (Figura {n1}). Las zonas industriales (Norte_Industrial y "
        "Bajio_Manufactura) consumen sistemáticamente más que las residenciales, urbanas y turísticas, y todas siguen un "
        "perfil horario con picos diurnos.")
    n2 = R.fig("fase2_red_temperatura_infraestructura")
    R.p(f"La Figura {n2} muestra que la sobrecarga crítica depende de la temperatura en forma de \"U\": aumenta tanto con "
        "frío extremo como, sobre todo, con calor por encima de 30 °C, y el efecto se amplifica en zonas industriales. "
        "La proporción de eventos críticos por año de instalación no muestra un patrón evidente; este punto se "
        "contrasta formalmente en la pregunta C3.")
    n3 = R.fig("fase2_red_correlacion")
    c = rd["corr_con_objetivo"]
    R.p(f"En la Figura {n3}, la corriente es la variable física más asociada al estado de carga "
        f"({c['corriente_a']:+.3f}), seguida a distancia por la temperatura ({c['temperatura_c']:+.3f}), el factor de "
        f"potencia ({c['factor_potencia']:+.3f}) y el voltaje ({c['voltaje_v']:+.3f}). La capacidad y la antigüedad de "
        f"la subestación prácticamente no se correlacionan con el estado de carga.")


def fase3_config(R: Informe, res):
    R.salto()
    R.h1("4. Fase 3: Entrenamiento, épocas y criterios de convergencia")
    R.p("Por la escala de las bases (millones de registros), cada caso se modeló sobre una muestra aleatoria "
        f"estratificada por la variable objetivo ({miles(C.MUESTRA_FRAUDE)} transacciones, {miles(C.MUESTRA_CHURN)} "
        f"usuarios y {miles(C.MUESTRA_RED)} lecturas), dividida en entrenamiento (70%), validación (15%) y prueba (15%), "
        "también de forma estratificada. La validación se usa para decidir parada temprana y umbrales; la prueba solo "
        "se usa para reportar resultados. Las variables numéricas se imputan con la mediana y se estandarizan; las "
        "categóricas se codifican con <i>one-hot</i>.")
    filas = [
        {"Modelo": "Regresión Logística", "Configuración": f"solver lbfgs, regularización L2 (C = 1), max_iter = {C.LR_MAX_ITER}",
         "Criterio de convergencia": "Rango solicitado de 150-300 iteraciones; se usa el techo de 300 y se traza la pérdida con 5 a 300 iteraciones."},
        {"Modelo": "XGBoost Classifier", "Configuración": f"n_estimators = {C.XGB_N_ESTIMATORS}, learning_rate = {C.XGB_LEARNING_RATE}, max_depth = {C.XGB_MAX_DEPTH}, subsample = 0.8, colsample_bytree = 0.8",
         "Criterio de convergencia": f"Techo de 1,000 árboles; parada temprana si la log-loss de validación no mejora en {C.XGB_EARLY_STOPPING} árboles."},
        {"Modelo": "Red Neuronal (MLP)", "Configuración": f"capas ocultas {C.MLP_CAPAS} con ReLU, salida softmax/sigmoide, optimizador Adam (lr = {C.MLP_LR}), lote = {C.MLP_BATCH}, L2 = {C.MLP_ALPHA}",
         "Criterio de convergencia": f"Backpropagation por épocas; mínimo {C.MLP_MIN_EPOCAS} épocas obligatorias y luego parada si val_loss no mejora en {C.MLP_PACIENCIA} épocas; se conservan los pesos de la época óptima."},
    ]
    R.tabla(pd.DataFrame(filas), "Configuración de los modelos y criterios de convergencia", anchos=[3 * cm, 6 * cm, 7 * cm])
    filas = []
    for caso, nombre in [("fraude", "Fraude"), ("churn", "Abandono"), ("red", "Red eléctrica")]:
        cv = res[caso]["convergencia"]
        filas.append({"Caso": nombre,
                      "LR: iteraciones usadas / máx.": f"{cv['lr']['iteraciones_usadas']} / {cv['lr']['max_iter']}" + (" (convergió)" if cv["lr"]["convergio"] else " (techo)"),
                      "XGBoost: árbol óptimo / construidos": f"{cv['xgb']['mejor_iteracion']} / {cv['xgb']['arboles_construidos']} (techo 1,000)",
                      "Red: época óptima / entrenadas": f"{cv['red']['epoca_optima']} / {cv['red']['epocas_entrenadas']}"})
    R.tabla(pd.DataFrame(filas), "Resultado de la convergencia de cada modelo en los tres casos", anchos=[2.6 * cm, 4.4 * cm, 4.6 * cm, 4.4 * cm])
    R.p("En los tres casos la Red Neuronal cumplió las 50 épocas mínimas y continuó hasta agotar la paciencia; cuando la "
        "época óptima (mínimo de val_loss) ocurre antes de la 50, significa que a partir de ella el modelo empieza a "
        "memorizar el entrenamiento y, por ello, se restauran los pesos de esa época. Las curvas de cada caso se presentan "
        "en la sección de resultados correspondiente.")


def repositorio(R: Informe):
    R.salto()
    R.h1("7. Repositorio del proyecto")
    R.p("El código fuente completo, el README detallado con instrucciones de instalación y ejecución, las tablas de "
        "resultados (CSV), las métricas (JSON) y todas las figuras de este documento se encuentran en el repositorio:")
    R.p(f'<link href="{C.REPOSITORIO}"><u><b>{C.REPOSITORIO}</b></u></link>', "portada_s")
    filas = [
        {"Ruta": "main.py", "Contenido": "Punto de entrada; ejecuta todas las fases o una en particular."},
        {"Ruta": "src/config.py", "Contenido": "Rutas, semillas, tamaños de muestra e hiperparámetros (épocas, iteraciones, árboles)."},
        {"Ruta": "src/etl.py", "Contenido": "Fase 1: extracción desde SQLite, limpieza, integración, ingeniería de variables y carga a Parquet."},
        {"Ruta": "src/caracterizacion.py", "Contenido": "Fase 2: estadística descriptiva, distribuciones y correlaciones."},
        {"Ruta": "src/modelos.py", "Contenido": "Fase 3: Regresión Logística, XGBoost y Red Neuronal por épocas; métricas y curvas."},
        {"Ruta": "src/caso_fraude.py, caso_churn.py, caso_red.py", "Contenido": "Respuestas a las preguntas A, B y C."},
        {"Ruta": "src/informe_pdf.py, informe_resultados.py", "Contenido": "Generación automática de este documento PDF."},
        {"Ruta": "resultados/", "Contenido": "Figuras (PNG), tablas (CSV) y métricas (JSON) generadas."},
    ]
    R.tabla(pd.DataFrame(filas), "Estructura del repositorio", anchos=[6 * cm, 10 * cm])
    R.p("Para reproducir los resultados: colocar las tres bases .db en la raíz del proyecto (o en data/), instalar las "
        "dependencias con <i>pip install -r requirements.txt</i> y ejecutar <i>python main.py</i>. Las bases no se incluyen en "
        "el repositorio porque superan el límite de 100 MB por archivo de GitHub.")
    R.h2("Referencias")
    for ref in [
        "Fayyad, U., Piatetsky-Shapiro, G. y Smyth, P. (1996). From data mining to knowledge discovery in databases. AI Magazine, 17(3), 37-54.",
        "Chen, T. y Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD, 785-794.",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
        "Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2, 56-67.",
        "Rumelhart, D. E., Hinton, G. E. y Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323, 533-536.",
        "Saito, T. y Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE, 10(3).",
    ]:
        R.p(ref)


def generar():
    from .informe_resultados import conclusiones, resultados_churn, resultados_fraude, resultados_red
    etl = {"fraude": cargar_metricas("etl_fraude"), "churn": cargar_metricas("etl_churn"), "red": cargar_metricas("etl_red")}
    f2 = {"fraude": cargar_metricas("fase2_fraude"), "churn": cargar_metricas("fase2_churn"), "red": cargar_metricas("fase2_red")}
    res = {"fraude": cargar_metricas("fraude"), "churn": cargar_metricas("churn"), "red": cargar_metricas("red")}
    R = Informe()
    portada(R)
    indice(R)
    introduccion(R, etl)
    metodologia(R, etl)
    fase2(R, f2)
    fase3_config(R, res)
    resultados_fraude(R, res["fraude"])
    resultados_churn(R, res["churn"])
    resultados_red(R, res["red"])
    conclusiones(R, res)
    repositorio(R)
    faltantes = set(R.manifiesto) - R.usadas
    if faltantes:
        print("Aviso: figuras no incluidas en el informe:", sorted(faltantes))
    salida = C.DIR_INFORME / "Proyecto_Parcial_2_ECBD.pdf"
    doc = Documento(str(salida), pagesize=letter, leftMargin=2.5 * cm, rightMargin=2.5 * cm, topMargin=2.2 * cm,
                    bottomMargin=2.2 * cm, title="Proyecto Parcial 2 - Extracción de Conocimiento en Bases de Datos",
                    author=", ".join(C.ALUMNOS))
    doc.multiBuild(R.h, onFirstPage=_encabezado, onLaterPages=_encabezado)
    print(f"Informe generado: {salida} ({R.n_fig} figuras, {R.n_tab} tablas)")
    return salida


if __name__ == "__main__":
    generar()
