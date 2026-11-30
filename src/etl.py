"""Fase 1 - ETL (Extracción, Transformación y Carga) de las tres bases SQLite.

Problemas de calidad detectados en el perfilado y corregidos aquí:
  * Registros duplicados (mismo identificador repetido).
  * Categorías con espacios y mayúsculas inconsistentes ("  masivo " vs "Masivo").
  * Valores centinela: -999, -50 y 999999.9 en columnas numéricas.
  * Voltaje almacenado como texto, a veces con unidad ("221.4 V").
  * Valores nulos en columnas numéricas y categóricas.
Los datos limpios se cargan en formato Parquet dentro de data_limpia/.
"""
import sqlite3

import numpy as np
import pandas as pd

from .config import DB_CHURN, DB_FRAUDE, DB_RED, DIR_LIMPIOS
from .utils import cronometro, guardar_metricas

DESCONOCIDO = "Desconocido"


# ----------------------------------------------------------------------------- helpers
def extraer(db, tabla: str) -> pd.DataFrame:
    with sqlite3.connect(db) as con:
        return pd.read_sql(f"SELECT * FROM [{tabla}]", con)


def normalizar_categoria(serie: pd.Series, canonicos: list[str]) -> pd.Series:
    """Quita espacios, unifica mayúsculas y asigna la forma canónica; nulos -> 'Desconocido'."""
    mapa = {c.lower(): c for c in canonicos}
    limpia = serie.astype("string").str.strip().str.lower().map(mapa)
    return limpia.fillna(DESCONOCIDO).astype(str)


def limpiar_rango(df: pd.DataFrame, col: str, minimo=None, maximo=None, log=None) -> int:
    """Convierte a NaN todo valor fuera del rango físico/lógico válido (incluye centinelas)."""
    s = pd.to_numeric(df[col], errors="coerce")
    invalido = pd.Series(False, index=df.index)
    if minimo is not None:
        invalido |= s < minimo
    if maximo is not None:
        invalido |= s > maximo
    n = int(invalido.sum())
    df[col] = s.mask(invalido)
    if log is not None:
        log[col] = n
    return n


def deduplicar(df: pd.DataFrame, clave: str) -> tuple[pd.DataFrame, int]:
    antes = len(df)
    df = df.drop_duplicates(subset=[clave], keep="first").reset_index(drop=True)
    return df, antes - len(df)


def resumen_tabla(nombre, original, limpio, duplicados, centinelas, cat_norm=None):
    return {
        "tabla": nombre,
        "filas_originales": int(len(original)),
        "duplicados_eliminados": int(duplicados),
        "filas_finales": int(len(limpio)),
        "nulos_originales": {k: int(v) for k, v in original.isna().sum().items() if v > 0},
        "valores_fuera_de_rango_a_nulo": {k: int(v) for k, v in centinelas.items() if v > 0},
        "categorias_corregidas": cat_norm or {},
    }


def _contar_mal_formateadas(serie: pd.Series, canonicos):
    s = serie.dropna().astype(str)
    return int((~s.isin(canonicos)).sum())


# ----------------------------------------------------------------------------- FRAUDE
def etl_fraude() -> dict:
    reporte = {}
    with cronometro("ETL fraude: extracción"):
        cli0 = extraer(DB_FRAUDE, "clientes")
        com0 = extraer(DB_FRAUDE, "comercios")
        tx0 = extraer(DB_FRAUDE, "transacciones")

    # Clientes
    cli, dup = deduplicar(cli0, "client_id")
    seg = ["Masivo", "Preferente", "Banca_Privada"]
    cat = {"segmento": _contar_mal_formateadas(cli["segmento"], seg)}
    cli["segmento"] = normalizar_categoria(cli["segmento"], seg)
    cen = {}
    limpiar_rango(cli, "edad", 18, 100, cen)
    limpiar_rango(cli, "ingreso_anual", 0, 5_000_000, cen)
    limpiar_rango(cli, "score_buro", 300, 850, cen)
    limpiar_rango(cli, "antiguedad_meses", 0, 600, cen)
    reporte["clientes"] = resumen_tabla("clientes", cli0, cli, dup, cen, cat)

    # Comercios
    com, dup = deduplicar(com0, "merchant_id")
    mcc = ["Restaurantes", "Supermercado", "Electronica", "Viajes", "Gaming", "Cripto"]
    paises = ["MX", "US", "CO", "BR", "ES", "NG"]
    cat = {"categoria_mcc": _contar_mal_formateadas(com["categoria_mcc"], mcc),
           "pais": _contar_mal_formateadas(com["pais"], paises)}
    com["categoria_mcc"] = normalizar_categoria(com["categoria_mcc"], mcc)
    com["pais"] = normalizar_categoria(com["pais"], paises)
    cen = {}
    limpiar_rango(com, "riesgo_historico", 0, 1, cen)
    reporte["comercios"] = resumen_tabla("comercios", com0, com, dup, cen, cat)

    # Transacciones
    with cronometro("ETL fraude: transformación de transacciones"):
        tx, dup = deduplicar(tx0, "tx_id")
        monedas = ["MXN", "USD", "EUR"]
        disp = ["Android", "iOS", "Web", "POS_Fisico"]
        cat = {"moneda": _contar_mal_formateadas(tx["moneda"], monedas),
               "dispositivo": _contar_mal_formateadas(tx["dispositivo"], disp)}
        tx["moneda"] = normalizar_categoria(tx["moneda"], monedas)
        tx["dispositivo"] = normalizar_categoria(tx["dispositivo"], disp)
        cen = {}
        limpiar_rango(tx, "monto", 0.01, 500_000, cen)   # -999, -50 y 999999.9 -> NaN
        limpiar_rango(tx, "intentos_pin", 0, 10, cen)
        reporte["transacciones"] = resumen_tabla("transacciones", tx0, tx, dup, cen, cat)

        ts = pd.to_datetime(tx["timestamp"], format="%Y-%m-%dT%H:%M:%S", errors="coerce")
        tx["hora"] = ts.dt.hour
        tx["dia_semana"] = ts.dt.dayofweek
        tx["mes"] = ts.dt.month
        tx["madrugada"] = tx["hora"].between(1, 5).astype(int)
        tx["fin_semana"] = (tx["dia_semana"] >= 5).astype(int)
        tx["log_monto"] = np.log1p(tx["monto"])

        # Variables de comportamiento del cliente (no usan la etiqueta, sin fuga de información)
        g = tx.groupby("client_id")["monto"]
        tx["n_tx_cliente"] = tx.groupby("client_id")["tx_id"].transform("count")
        tx["monto_medio_cliente"] = g.transform("mean")
        tx["ratio_monto_cliente"] = tx["monto"] / tx["monto_medio_cliente"]
        tx = tx.sort_values(["client_id", "timestamp"])
        tx["min_desde_tx_previa"] = (ts.loc[tx.index].groupby(tx["client_id"]).diff()
                                     .dt.total_seconds() / 60)
        tx = tx.sort_index()
        tx["n_tx_comercio"] = tx.groupby("merchant_id")["tx_id"].transform("count")

    with cronometro("ETL fraude: integración y carga"):
        df = (tx.merge(cli, on="client_id", how="left")
                .merge(com, on="merchant_id", how="left"))
        for c in ["segmento", "categoria_mcc", "pais"]:
            df[c] = df[c].fillna(DESCONOCIDO)
        df["mcc_alto_riesgo"] = df["categoria_mcc"].isin(["Cripto", "Gaming", "Electronica"]).astype(int)
        df["log_ingreso"] = np.log1p(df["ingreso_anual"])
        df = df.drop(columns=["timestamp"])
        df.to_parquet(DIR_LIMPIOS / "fraude.parquet", index=False)

    reporte["integrado"] = {"filas": int(len(df)), "columnas": list(df.columns),
                            "tasa_fraude": float(df["is_fraud"].mean())}
    guardar_metricas("etl_fraude", reporte)
    return reporte


# ----------------------------------------------------------------------------- CHURN
def etl_churn() -> dict:
    reporte = {}
    with cronometro("ETL churn: extracción"):
        us0 = extraer(DB_CHURN, "usuarios")
        se0 = extraer(DB_CHURN, "sesiones_web")
        or0 = extraer(DB_CHURN, "ordenes_compra")

    us, dup = deduplicar(us0, "user_id")
    canales = ["Social_Ads", "Paid_Search", "Organico", "Email", "Referido"]
    cat = {"canal_adquisicion": _contar_mal_formateadas(us["canal_adquisicion"], canales)}
    us["canal_adquisicion"] = normalizar_categoria(us["canal_adquisicion"], canales)
    cen = {}
    limpiar_rango(us, "edad", 15, 100, cen)
    reporte["usuarios"] = resumen_tabla("usuarios", us0, us, dup, cen, cat)

    with cronometro("ETL churn: sesiones"):
        se, dup = deduplicar(se0, "session_id")
        oss = ["Android", "iOS", "Windows", "macOS"]
        cat = {"dispositivo_os": _contar_mal_formateadas(se["dispositivo_os"], oss)}
        se["dispositivo_os"] = normalizar_categoria(se["dispositivo_os"], oss)
        cen = {}
        limpiar_rango(se, "duracion_seg", 0, 86_400, cen)
        limpiar_rango(se, "paginas_vistas", 0, 500, cen)
        reporte["sesiones_web"] = resumen_tabla("sesiones_web", se0, se, dup, cen, cat)
        agg_s = se.groupby("user_id").agg(
            n_sesiones=("session_id", "count"),
            duracion_promedio_sesion=("duracion_seg", "mean"),
            paginas_promedio=("paginas_vistas", "mean"),
            tasa_rebote=("rebote", "mean"),
        )
        os_principal = (se[se["dispositivo_os"] != DESCONOCIDO]
                        .groupby(["user_id", "dispositivo_os"]).size().reset_index(name="n")
                        .sort_values(["user_id", "n"], ascending=[True, False])
                        .drop_duplicates("user_id").set_index("user_id")["dispositivo_os"])
        agg_s["os_principal"] = os_principal

    with cronometro("ETL churn: órdenes"):
        od, dup = deduplicar(or0, "order_id")
        cen = {}
        limpiar_rango(od, "total_pagado", 0.01, 500_000, cen)
        limpiar_rango(od, "calificacion_estrellas", 1, 5, cen)
        limpiar_rango(od, "dias_envio", 0, 60, cen)
        reporte["ordenes_compra"] = resumen_tabla("ordenes_compra", or0, od, dup, cen)
        agg_o = od.groupby("user_id").agg(
            n_ordenes=("order_id", "count"),
            gasto_total=("total_pagado", "sum"),
            ticket_promedio=("total_pagado", "mean"),
            dias_envio=("dias_envio", "mean"),
            dias_envio_max=("dias_envio", "max"),
            tasa_devoluciones=("devuelto", "mean"),
            calificacion_promedio=("calificacion_estrellas", "mean"),
        )

    df = us.merge(agg_s, on="user_id", how="left").merge(agg_o, on="user_id", how="left")
    df["n_sesiones"] = df["n_sesiones"].fillna(0)
    df["n_ordenes"] = df["n_ordenes"].fillna(0)
    df["gasto_total"] = df["gasto_total"].fillna(0)
    df["os_principal"] = df["os_principal"].fillna(DESCONOCIDO)
    df["sin_compras"] = (df["n_ordenes"] == 0).astype(int)
    df["sin_sesiones"] = (df["n_sesiones"] == 0).astype(int)
    df["ordenes_por_sesion"] = df["n_ordenes"] / df["n_sesiones"].replace(0, np.nan)
    df.to_parquet(DIR_LIMPIOS / "churn.parquet", index=False)
    reporte["integrado"] = {"filas": int(len(df)), "columnas": list(df.columns),
                            "distribucion_clases": df["riesgo_abandono"].value_counts().sort_index().to_dict()}
    guardar_metricas("etl_churn", reporte)
    return reporte


# ----------------------------------------------------------------------------- RED ELÉCTRICA
UMBRAL_ELEVADA_KWH = 150.0
UMBRAL_CRITICA_KWH = 200.0
FECHA_BASE = pd.Timestamp("2023-01-01 00:00:00")
ANIO_REFERENCIA = 2025
ZONAS = ["Norte_Industrial", "Bajio_Manufactura", "Centro_Urbano", "Sur_Residencial", "Costa_Turistica"]


def etl_red() -> dict:
    reporte = {}
    with cronometro("ETL red: extracción"):
        sub0 = extraer(DB_RED, "subestaciones")
        cl0 = extraer(DB_RED, "telemetria_clima")
        le0 = extraer(DB_RED, "lecturas_medidores")

    sub, dup = deduplicar(sub0, "substation_id")
    sub["zona"] = normalizar_categoria(sub["zona"], ZONAS)
    sub["antiguedad_anios"] = ANIO_REFERENCIA - sub["anio_instalacion"]
    sub["pre_2005"] = (sub["anio_instalacion"] < 2005).astype(int)
    reporte["subestaciones"] = resumen_tabla("subestaciones", sub0, sub, dup, {})

    with cronometro("ETL red: clima"):
        cl, dup = deduplicar(cl0, "clima_id")
        cat = {"zona": _contar_mal_formateadas(cl["zona"], ZONAS)}
        cl["zona"] = normalizar_categoria(cl["zona"], ZONAS)
        cen = {}
        limpiar_rango(cl, "temperatura_c", -30, 60, cen)
        limpiar_rango(cl, "humedad_pct", 0, 100, cen)
        limpiar_rango(cl, "velocidad_viento", 0, 200, cen)
        reporte["telemetria_clima"] = resumen_tabla("telemetria_clima", cl0, cl, dup, cen, cat)
        # Varias lecturas de clima por zona-hora: se promedian; sin zona no se pueden unir.
        clima = (cl[cl["zona"] != DESCONOCIDO]
                 .groupby(["zona", "hora_idx"], as_index=False)[["temperatura_c", "humedad_pct", "velocidad_viento"]]
                 .mean())

    with cronometro("ETL red: lecturas de medidores"):
        le, dup = deduplicar(le0, "lectura_id")
        cat = {"zona": _contar_mal_formateadas(le["zona"], ZONAS),
               "voltaje_v (texto con unidad 'V')": int(le["voltaje_v"].astype("string").str.contains("V", na=False).sum())}
        le["voltaje_v"] = pd.to_numeric(le["voltaje_v"].astype("string").str.replace("V", "", regex=False).str.strip(),
                                        errors="coerce")
        cen = {}
        limpiar_rango(le, "voltaje_v", 100, 400, cen)        # -50, -999, 999999.9 -> NaN
        limpiar_rango(le, "corriente_a", 0, 2_000, cen)
        limpiar_rango(le, "factor_potencia", 0, 1, cen)
        limpiar_rango(le, "consumo_kwh", 0, 10_000, cen)
        reporte["lecturas_medidores"] = resumen_tabla("lecturas_medidores", le0, le, dup, cen, cat)
        # La zona oficial se toma del catálogo de subestaciones (corrige nulos/inconsistencias)
        le = le.drop(columns=["zona"]).merge(sub, on="substation_id", how="left")
        le = le.merge(clima, on=["zona", "hora_idx"], how="left")
        fecha = FECHA_BASE + pd.to_timedelta(le["hora_idx"], unit="h")
        le["hora_dia"] = fecha.dt.hour
        le["dia_semana"] = fecha.dt.dayofweek
        le["mes"] = fecha.dt.month
        le["zona_industrial"] = le["zona"].isin(["Norte_Industrial", "Bajio_Manufactura"]).astype(int)
        le["potencia_aparente_kva"] = le["voltaje_v"] * le["corriente_a"] / 1000
        # Variable objetivo: estado de carga a partir del consumo medido
        le["estado_carga"] = np.select(
            [le["consumo_kwh"] >= UMBRAL_CRITICA_KWH, le["consumo_kwh"] >= UMBRAL_ELEVADA_KWH],
            [2, 1], default=0)
        le = le[le["consumo_kwh"].notna()].reset_index(drop=True)
        le.to_parquet(DIR_LIMPIOS / "red.parquet", index=False)

    reporte["integrado"] = {
        "filas": int(len(le)), "columnas": list(le.columns),
        "definicion_objetivo": (f"0 = Carga nominal (< {UMBRAL_ELEVADA_KWH:.0f} kWh), "
                                f"1 = Carga elevada ({UMBRAL_ELEVADA_KWH:.0f}-{UMBRAL_CRITICA_KWH:.0f} kWh), "
                                f"2 = Sobrecarga crítica (>= {UMBRAL_CRITICA_KWH:.0f} kWh)"),
        "distribucion_clases": le["estado_carga"].value_counts().sort_index().to_dict(),
        "lecturas_sin_clima": int(le["temperatura_c"].isna().sum()),
    }
    guardar_metricas("etl_red", reporte)
    return reporte


def ejecutar_etl():
    etl_fraude()
    etl_churn()
    etl_red()


if __name__ == "__main__":
    ejecutar_etl()
