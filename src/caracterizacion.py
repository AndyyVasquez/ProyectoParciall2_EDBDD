"""Fase 2 - Caracterización de variables (estadística descriptiva y análisis exploratorio)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DIR_LIMPIOS
from .utils import PALETA, cronometro, guardar_figura, guardar_metricas, guardar_tabla, reiniciar_manifiesto

ETAPA = "fase2"


def describir(df, columnas):
    d = df[columnas].describe(percentiles=[.25, .5, .75]).T
    d["nulos_%"] = df[columnas].isna().mean() * 100
    d["asimetria"] = df[columnas].skew()
    d = d.reset_index().rename(columns={"index": "variable"})
    return d.round(3)


def heatmap_corr(df, columnas, titulo):
    corr = df[columnas].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(0.55 * len(columnas) + 3, 0.5 * len(columnas) + 2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(columnas)), columnas, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(columnas)), columnas, fontsize=7)
    for i in range(len(columnas)):
        for j in range(len(columnas)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlación de Spearman")
    ax.set_title(titulo)
    return fig, corr


def tasa_por(df, col, objetivo):
    return df.groupby(col, observed=True)[objetivo].agg(["mean", "count"]).reset_index()


# ----------------------------------------------------------------------------- fraude
def caracterizar_fraude():
    df = pd.read_parquet(DIR_LIMPIOS / "fraude.parquet")
    num = ["monto", "intentos_pin", "hora", "edad", "ingreso_anual", "score_buro", "antiguedad_meses",
           "riesgo_historico", "n_tx_cliente", "ratio_monto_cliente", "min_desde_tx_previa"]
    desc = describir(df, num)
    guardar_tabla(desc, "fase2_fraude_descriptiva")
    res = {"descriptiva": desc, "n": len(df), "tasa_fraude": df["is_fraud"].mean()}

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    vc = df["is_fraud"].value_counts().sort_index()
    ax[0].bar(["Legítima (0)", "Fraude (1)"], vc.values, color=[PALETA[0], PALETA[1]])
    for i, v in enumerate(vc.values):
        ax[0].text(i, v, f"{v:,}\n({v / vc.sum():.1%})", ha="center", va="bottom", fontsize=8)
    ax[0].set(title="Balance de clases", ylabel="Transacciones")
    ax[0].set_ylim(0, vc.max() * 1.2)
    for k, c in [(0, PALETA[0]), (1, PALETA[1])]:
        ax[1].hist(df.loc[df["is_fraud"] == k, "log_monto"].dropna(), bins=60, density=True, alpha=0.55,
                   color=c, label="Fraude" if k else "Legítima")
    ax[1].set(title="Distribución de log(1 + monto)", xlabel="log(1+monto)", ylabel="Densidad")
    ax[1].legend()
    t = tasa_por(df, "hora", "is_fraud")
    ax[2].bar(t["hora"], t["mean"] * 100, color=[PALETA[1] if 1 <= h <= 5 else PALETA[0] for h in t["hora"]])
    ax[2].set(title="Tasa de fraude por hora del día", xlabel="Hora", ylabel="% fraude")
    guardar_figura(fig, ETAPA, "fraude_distribuciones",
                   "Fraude: balance de clases, distribución del monto y tasa de fraude por hora",
                   "Las barras naranjas marcan el horario de madrugada (01:00-05:59).")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    t = tasa_por(df, "intentos_pin", "is_fraud")
    ax[0].bar(t["intentos_pin"].astype(int).astype(str), t["mean"] * 100, color=PALETA[0])
    ax[0].set(title="Tasa de fraude por intentos de PIN", xlabel="Intentos de PIN", ylabel="% fraude")
    t = tasa_por(df, "categoria_mcc", "is_fraud").sort_values("mean")
    ax[1].barh(t["categoria_mcc"], t["mean"] * 100, color=PALETA[2])
    ax[1].set(title="Tasa de fraude por categoría MCC", xlabel="% fraude")
    t = tasa_por(df, "dispositivo", "is_fraud").sort_values("mean")
    ax[2].barh(t["dispositivo"], t["mean"] * 100, color=PALETA[3])
    ax[2].set(title="Tasa de fraude por dispositivo", xlabel="% fraude")
    guardar_figura(fig, ETAPA, "fraude_categoricas", "Fraude: tasa de fraude por variables categóricas y PIN")

    fig, corr = heatmap_corr(df.sample(500_000, random_state=1), num + ["is_fraud"],
                             "Fraude: correlación de Spearman entre variables")
    guardar_figura(fig, ETAPA, "fraude_correlacion", "Fraude: matriz de correlación de Spearman")
    res["corr_con_objetivo"] = corr["is_fraud"].drop("is_fraud").round(4).to_dict()
    guardar_metricas("fase2_fraude", res)


# ----------------------------------------------------------------------------- churn
NOMBRES_CHURN = {0: "Riesgo Bajo (0)", 1: "Riesgo Medio (1)", 2: "Riesgo Alto (2)"}


def caracterizar_churn():
    df = pd.read_parquet(DIR_LIMPIOS / "churn.parquet")
    num = ["edad", "n_sesiones", "duracion_promedio_sesion", "paginas_promedio", "tasa_rebote", "n_ordenes",
           "gasto_total", "ticket_promedio", "dias_envio", "dias_envio_max", "tasa_devoluciones",
           "calificacion_promedio", "suscripcion_prime"]
    desc = describir(df, num)
    guardar_tabla(desc, "fase2_churn_descriptiva")
    medias = df.groupby("riesgo_abandono")[num].mean().T.round(3)
    medias.columns = [NOMBRES_CHURN[c] for c in medias.columns]
    guardar_tabla(medias.reset_index().rename(columns={"index": "variable"}), "fase2_churn_medias_por_clase")
    res = {"descriptiva": desc, "n": len(df),
           "distribucion": df["riesgo_abandono"].value_counts().sort_index().to_dict(),
           "medias_por_clase": medias.reset_index().rename(columns={"index": "variable"})}

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    vc = df["riesgo_abandono"].value_counts().sort_index()
    ax[0].bar([NOMBRES_CHURN[i] for i in vc.index], vc.values, color=PALETA[:3])
    for i, v in enumerate(vc.values):
        ax[0].text(i, v, f"{v:,}\n({v / vc.sum():.1%})", ha="center", va="bottom", fontsize=8)
    ax[0].set_ylim(0, vc.max() * 1.2)
    ax[0].set(title="Distribución de la variable objetivo", ylabel="Usuarios")
    ct = pd.crosstab(df["canal_adquisicion"], df["riesgo_abandono"], normalize="index") * 100
    ct.plot(kind="barh", stacked=True, ax=ax[1], color=PALETA[:3], legend=False)
    ax[1].set(title="Composición de riesgo por canal de adquisición", xlabel="% usuarios", ylabel="")
    ax[1].legend([NOMBRES_CHURN[c] for c in ct.columns], fontsize=7, loc="lower right")
    guardar_figura(fig, ETAPA, "churn_clases", "Abandono: distribución de clases y composición por canal")

    claves = ["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones",
              "calificacion_promedio", "n_sesiones"]
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.2))
    for a, c in zip(axs.ravel(), claves):
        datos = [df.loc[df["riesgo_abandono"] == k, c].dropna() for k in (0, 1, 2)]
        bp = a.boxplot(datos, tick_labels=["Bajo", "Medio", "Alto"], showfliers=False, patch_artist=True)
        for p, col in zip(bp["boxes"], PALETA):
            p.set_facecolor(col)
            p.set_alpha(0.6)
        a.set_title(c)
    guardar_figura(fig, ETAPA, "churn_boxplots",
                   "Abandono: distribución de variables de navegación y logística por nivel de riesgo")

    fig, corr = heatmap_corr(df, num + ["riesgo_abandono"], "Abandono: correlación de Spearman")
    guardar_figura(fig, ETAPA, "churn_correlacion", "Abandono: matriz de correlación de Spearman")
    res["corr_con_objetivo"] = corr["riesgo_abandono"].drop("riesgo_abandono").round(4).to_dict()
    guardar_metricas("fase2_churn", res)


# ----------------------------------------------------------------------------- red eléctrica
NOMBRES_RED = {0: "Nominal (0)", 1: "Elevada (1)", 2: "Sobrecarga crítica (2)"}


def caracterizar_red():
    df = pd.read_parquet(DIR_LIMPIOS / "red.parquet")
    num = ["voltaje_v", "corriente_a", "factor_potencia", "consumo_kwh", "temperatura_c", "humedad_pct",
           "velocidad_viento", "capacidad_mw", "antiguedad_anios", "hora_dia"]
    desc = describir(df, num)
    guardar_tabla(desc, "fase2_red_descriptiva")
    res = {"descriptiva": desc, "n": len(df),
           "distribucion": df["estado_carga"].value_counts().sort_index().to_dict()}

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].hist(df["consumo_kwh"], bins=80, color=PALETA[0], alpha=0.8)
    ax[0].axvline(150, color=PALETA[4], ls="--", label="150 kWh (elevada)")
    ax[0].axvline(200, color=PALETA[1], ls="--", label="200 kWh (crítica)")
    ax[0].set(title="Consumo por lectura y umbrales de clase", xlabel="consumo_kwh", ylabel="Lecturas")
    ax[0].legend(fontsize=7)
    vc = df["estado_carga"].value_counts().sort_index()
    ax[1].bar([NOMBRES_RED[i] for i in vc.index], vc.values, color=[PALETA[2], PALETA[4], PALETA[1]])
    for i, v in enumerate(vc.values):
        ax[1].text(i, v, f"{v:,}\n({v / vc.sum():.1%})", ha="center", va="bottom", fontsize=8)
    ax[1].set_ylim(0, vc.max() * 1.2)
    ax[1].tick_params(axis="x", labelsize=7)
    ax[1].set(title="Distribución del estado de carga")
    perfil = df.groupby(["hora_dia", "zona"])["consumo_kwh"].mean().unstack()
    perfil.plot(ax=ax[2], color=PALETA[:5], lw=1.2)
    ax[2].set(title="Perfil horario de consumo por zona", xlabel="Hora del día", ylabel="kWh promedio")
    ax[2].legend(fontsize=6)
    guardar_figura(fig, ETAPA, "red_distribuciones",
                   "Red eléctrica: consumo, definición de clases y perfil horario por zona")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    bins = pd.cut(df["temperatura_c"], [-30, 10, 15, 20, 25, 30, 35, 60])
    t = df.groupby([bins, "zona_industrial"], observed=True)["estado_carga"].apply(lambda s: (s == 2).mean() * 100).unstack()
    t.columns = ["No industrial", "Industrial"]
    t.plot(kind="bar", ax=ax[0], color=[PALETA[0], PALETA[1]])
    ax[0].set(title="% de sobrecarga crítica por temperatura", xlabel="Temperatura (°C)", ylabel="% lecturas clase 2")
    ax[0].tick_params(axis="x", rotation=30)
    t2 = df.groupby("anio_instalacion")["estado_carga"].apply(lambda s: (s == 2).mean() * 100)
    ax[1].bar(t2.index, t2.values, color=[PALETA[1] if a < 2005 else PALETA[0] for a in t2.index])
    ax[1].set(title="% de sobrecarga crítica por año de instalación", xlabel="Año", ylabel="% lecturas clase 2")
    guardar_figura(fig, ETAPA, "red_temperatura_infraestructura",
                   "Red eléctrica: sobrecarga crítica según temperatura, tipo de zona y año de instalación",
                   "En la gráfica derecha, las barras naranjas son subestaciones instaladas antes de 2005.")

    fig, corr = heatmap_corr(df.sample(500_000, random_state=1), num + ["estado_carga"],
                             "Red eléctrica: correlación de Spearman")
    guardar_figura(fig, ETAPA, "red_correlacion", "Red eléctrica: matriz de correlación de Spearman")
    res["corr_con_objetivo"] = corr["estado_carga"].drop("estado_carga").round(4).to_dict()
    guardar_metricas("fase2_red", res)


def ejecutar_caracterizacion():
    reiniciar_manifiesto(ETAPA)
    with cronometro("Fase 2: fraude"):
        caracterizar_fraude()
    with cronometro("Fase 2: churn"):
        caracterizar_churn()
    with cronometro("Fase 2: red"):
        caracterizar_red()


if __name__ == "__main__":
    ejecutar_caracterizacion()
