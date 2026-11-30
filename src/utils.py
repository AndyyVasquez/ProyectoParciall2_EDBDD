"""Utilidades compartidas: registro de figuras numeradas, guardado de métricas y tablas."""
import json
import time
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DIR_FIGURAS, DIR_METRICAS, DIR_TABLAS

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
})

PALETA = ["#2a6f97", "#e07a5f", "#3d9970", "#8e6bbf", "#c9a227", "#6c757d"]


def _ruta_manifiesto(etapa: str):
    return DIR_FIGURAS / f"manifiesto_{etapa}.json"


def reiniciar_manifiesto(etapa: str):
    _ruta_manifiesto(etapa).write_text("[]", encoding="utf-8")


def guardar_figura(fig, etapa: str, nombre: str, titulo: str, descripcion: str = ""):
    """Guarda la figura en PNG y la registra en el manifiesto de la etapa.

    El manifiesto conserva el orden de generación; el informe PDF numera las
    figuras de forma consecutiva a partir de él.
    """
    archivo = DIR_FIGURAS / f"{etapa}_{nombre}.png"
    fig.tight_layout()
    fig.savefig(archivo, bbox_inches="tight")
    plt.close(fig)
    ruta = _ruta_manifiesto(etapa)
    manifiesto = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else []
    manifiesto = [m for m in manifiesto if m["archivo"] != archivo.name]
    manifiesto.append({"archivo": archivo.name, "titulo": titulo, "descripcion": descripcion})
    ruta.write_text(json.dumps(manifiesto, ensure_ascii=False, indent=2), encoding="utf-8")
    return archivo


def _a_json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, pd.Series):
        return o.to_dict()
    return str(o)


def guardar_metricas(nombre: str, datos: dict):
    (DIR_METRICAS / f"{nombre}.json").write_text(
        json.dumps(datos, ensure_ascii=False, indent=2, default=_a_json), encoding="utf-8")


def cargar_metricas(nombre: str) -> dict:
    return json.loads((DIR_METRICAS / f"{nombre}.json").read_text(encoding="utf-8"))


def guardar_tabla(df: pd.DataFrame, nombre: str):
    df.to_csv(DIR_TABLAS / f"{nombre}.csv", index=False, encoding="utf-8")


@contextmanager
def cronometro(texto: str):
    t0 = time.time()
    print(f"[..] {texto}", flush=True)
    yield
    print(f"[ok] {texto} ({time.time() - t0:.1f} s)", flush=True)
