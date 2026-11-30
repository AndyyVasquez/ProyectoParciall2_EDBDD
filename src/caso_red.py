"""Caso C - Estabilidad de la red eléctrica (smart_grid_energy.db).

Variable objetivo (construida en el ETL a partir de consumo_kwh, que se excluye de las entradas):
  0 = Carga nominal (< 150 kWh), 1 = Carga elevada (150-200 kWh), 2 = Sobrecarga crítica (>= 200 kWh).

Preguntas:
  C1. Recall y precisión de la red neuronal para la Clase 2 con temperatura > 30 °C en zonas industriales.
  C2. Combinación física (voltaje, corriente, factor de potencia, temperatura) que separa carga nominal y elevada en el PCA.
  C3. ¿Las subestaciones anteriores a 2005 tienen más error de clasificación o más eventos críticos?
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import config as C
from .modelos import (dividir, entrenar_logistica, entrenar_red_neuronal, entrenar_xgboost, evaluar_multiclase,
                      grafica_convergencia, grafica_matrices_confusion, muestra_estratificada, preparar)
from .utils import PALETA, cronometro, guardar_figura, guardar_metricas, guardar_tabla, reiniciar_manifiesto

ETAPA = "red"
OBJ = "estado_carga"
CLASES = ["Nominal", "Elevada", "Sobrecarga critica"]
FISICAS = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c"]
NUM = FISICAS + ["humedad_pct", "velocidad_viento", "hora_dia", "dia_semana", "mes", "capacidad_mw",
                 "antiguedad_anios", "zona_industrial"]
CAT = ["zona"]


def cargar():
    df = pd.read_parquet(C.DIR_LIMPIOS / "red.parquet")
    completo = df[["substation_id", "anio_instalacion", "pre_2005", "zona", OBJ, "temperatura_c", "zona_industrial"]].copy()
    return muestra_estratificada(df, OBJ, C.MUESTRA_RED), completo


def metricas_clase2(y, pred):
    return {"n": int(len(y)), "n_clase2_real": int((y == 2).sum()),
            "recall_clase2": float(recall_score(y == 2, pred == 2, zero_division=0)),
            "precision_clase2": float(precision_score(y == 2, pred == 2, zero_division=0))}


def c2_direccion(base):
    """Complemento del PCA: poder discriminante de cada variable física y dirección lineal óptima.

    Con variables casi incorrelacionadas los autovalores del PCA son casi iguales y la rotación de
    los componentes es poco estable, así que se contrasta con (a) la AUC univariada de cada variable
    para nominal vs elevada y (b) los coeficientes estandarizados de una regresión logística con las
    cuatro variables, que dan la combinación lineal que mejor separa ambos estados.
    """
    from sklearn.linear_model import LogisticRegression
    Z = StandardScaler().fit_transform(base[FISICAS])
    y = (base[OBJ].to_numpy() >= 1).astype(int)
    lr = LogisticRegression(max_iter=C.LR_MAX_ITER).fit(Z, y)
    coef = lr.coef_[0]
    filas = []
    for i, v in enumerate(FISICAS):
        auc = roc_auc_score(y, Z[:, i])
        filas.append({"variable": v, "auc_univariada": auc, "coef_estandarizado": coef[i],
                      "peso_relativo": abs(coef[i]) / np.abs(coef).sum()})
    corr = np.corrcoef(Z, rowvar=False)
    return pd.DataFrame(filas), roc_auc_score(y, lr.decision_function(Z)), float(np.abs(corr[np.triu_indices(4, 1)]).max())


ETIQUETAS_C1 = {
    "Global (todo el conjunto de prueba)": "Global",
    "Zonas industriales, T > 30 °C": "Industrial\nT > 30 °C",
    "Norte_Industrial, T > 30 °C": "Norte_Ind.\nT > 30 °C",
    "Bajio_Manufactura, T > 30 °C": "Bajío_Manuf.\nT > 30 °C",
    "Zonas industriales, T <= 30 °C": "Industrial\nT <= 30 °C",
    "Zonas no industriales, T > 30 °C": "No industrial\nT > 30 °C",
}


def grafica_c1(c1, escs, u_c2):
    sel = c1[c1["modelo"].str.startswith("Red Neuronal")]
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    x = np.arange(len(escs))
    for i, (metr, col) in enumerate([("recall_clase2", PALETA[0]), ("precision_clase2", PALETA[1])]):
        for j, (nm, hatch) in enumerate([("Red Neuronal", ""), (f"Red Neuronal (umbral clase 2 = {u_c2:.2f})", "//")]):
            vals = sel[sel["modelo"] == nm].set_index("escenario").loc[escs, metr]
            ax[i].bar(x + (j - 0.5) * 0.38, vals, 0.38, color=col, hatch=hatch, alpha=0.9 if j == 0 else 0.6,
                      label="argmax" if j == 0 else f"umbral clase 2 = {u_c2:.2f}")
            for xi, v in zip(x, vals):
                ax[i].text(xi + (j - 0.5) * 0.38, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
        ax[i].set_xticks(x, [ETIQUETAS_C1.get(e, e) for e in escs], fontsize=8)
        ax[i].set(title=("Recall" if i == 0 else "Precisión") + " de la Red Neuronal en Sobrecarga Crítica (Clase 2)", ylim=(0, 1.1))
        ax[i].legend(fontsize=7, loc="upper right")
    guardar_figura(fig, ETAPA, "c1_sobrecarga", "Red eléctrica (C1): recall y precisión de la Red Neuronal para la Clase 2 por escenario")


def ejecutar():
    reiniciar_manifiesto(ETAPA)
    df, completo = cargar()
    tr, va, te = dividir(df, OBJ)
    pre, nombres, (Xtr, ytr), (Xva, yva), (Xte, yte) = preparar(tr, va, te, NUM, CAT, OBJ)
    print(f"Red: train={Xtr.shape}, val={Xva.shape}, test={Xte.shape}")

    lr, curva_lr, info_lr = entrenar_logistica(Xtr, ytr, Xva, yva)
    xg, curva_xgb, info_xgb = entrenar_xgboost(Xtr, ytr, Xva, yva, 3)
    nn, hist, info_nn = entrenar_red_neuronal(Xtr, ytr, Xva, yva, np.array([0, 1, 2]))
    modelos = {"Regresión Logística": lr, "XGBoost": xg, "Red Neuronal": nn}
    proba = {k: m.predict_proba(Xte) for k, m in modelos.items()}
    metricas = {k: evaluar_multiclase(yte, p, CLASES) for k, p in proba.items()}
    tabla = pd.DataFrame([{"modelo": k, "accuracy": v["accuracy"], "f1_macro": v["f1_macro"],
                           "f1_ponderado": v["f1_ponderado"], "log_loss": v["log_loss"],
                           **{f"recall_{c}": v["por_clase"][c]["recall"] for c in CLASES},
                           **{f"precision_{c}": v["por_clase"][c]["precision"] for c in CLASES}}
                          for k, v in metricas.items()])
    guardar_tabla(tabla.round(4), "red_metricas_test")
    fig = grafica_convergencia(curva_lr, curva_xgb, hist, info_xgb, info_nn, "Red eléctrica: convergencia de los tres modelos")
    guardar_figura(fig, ETAPA, "convergencia", "Red eléctrica: curvas de convergencia (LR, XGBoost y Red Neuronal)")
    fig = grafica_matrices_confusion({k: v["matriz_confusion"] for k, v in metricas.items()},
                                     ["Nominal", "Elevada", "Crítica"], "Red eléctrica: matrices de confusión (prueba)")
    guardar_figura(fig, ETAPA, "matrices_confusion", "Red eléctrica: matrices de confusión de los tres modelos en prueba")

    # ---------------------------------------------------------------- C1
    pred = {k: p.argmax(1) for k, p in proba.items()}
    # Umbral alternativo para la clase 2 (máximo F1 de la clase 2 en validación)
    p2_va = nn.predict_proba(Xva)[:, 2]
    cand = np.round(np.arange(0.05, 0.95, 0.01), 2)
    f1s = [2 * precision_score(yva == 2, p2_va >= u, zero_division=0) * recall_score(yva == 2, p2_va >= u)
           / max(precision_score(yva == 2, p2_va >= u, zero_division=0) + recall_score(yva == 2, p2_va >= u), 1e-9)
           for u in cand]
    u_c2 = float(cand[int(np.argmax(f1s))])
    pred_nn_u = np.where(proba["Red Neuronal"][:, 2] >= u_c2, 2, pred["Red Neuronal"])

    temp = te["temperatura_c"].to_numpy()
    ind = te["zona_industrial"].to_numpy() == 1
    escenarios = {
        "Global (todo el conjunto de prueba)": np.ones(len(te), bool),
        "Zonas industriales, T > 30 °C": ind & (temp > 30),
        "Norte_Industrial, T > 30 °C": (te["zona"].to_numpy() == "Norte_Industrial") & (temp > 30),
        "Bajio_Manufactura, T > 30 °C": (te["zona"].to_numpy() == "Bajio_Manufactura") & (temp > 30),
        "Zonas industriales, T <= 30 °C": ind & (temp <= 30),
        "Zonas no industriales, T > 30 °C": ~ind & (temp > 30),
    }
    c1 = []
    for esc, m in escenarios.items():
        for nm in modelos:
            c1.append({"escenario": esc, "modelo": nm, **metricas_clase2(yte[m], pred[nm][m])})
        c1.append({"escenario": esc, "modelo": f"Red Neuronal (umbral clase 2 = {u_c2:.2f})",
                   **metricas_clase2(yte[m], pred_nn_u[m])})
    c1 = pd.DataFrame(c1)
    guardar_tabla(c1.round(4), "red_c1_sobrecarga")
    grafica_c1(c1, list(escenarios), u_c2)

    # ---------------------------------------------------------------- C2 PCA física
    with cronometro("C2 PCA de variables físicas"):
        base = df[FISICAS + [OBJ]].dropna()
        esc = StandardScaler().fit(base[FISICAS])
        Z = esc.transform(base[FISICAS])
        pca = PCA(n_components=4, random_state=C.SEMILLA).fit(Z)
        S = pca.transform(Z)
        cargas = pd.DataFrame(pca.components_.T, index=FISICAS, columns=[f"PC{i + 1}" for i in range(4)])
        y_el = (base[OBJ].to_numpy() >= 1).astype(int)       # nominal vs elevada (1 o 2)
        sep = []
        for i in range(4):
            auc = roc_auc_score(y_el, S[:, i])
            sep.append({"componente": f"PC{i + 1}", "varianza_explicada": pca.explained_variance_ratio_[i],
                        "auc_nominal_vs_elevada": max(auc, 1 - auc),
                        **{f"media_{CLASES[k]}": S[base[OBJ].to_numpy() == k, i].mean() for k in range(3)}})
        sep = pd.DataFrame(sep)
        direccion, auc_direccion, corr_max = c2_direccion(base)
    guardar_tabla(direccion.round(4), "red_c2_direccion")
    guardar_tabla(cargas.round(4).reset_index().rename(columns={"index": "variable"}), "red_c2_cargas")
    guardar_tabla(sep.round(4), "red_c2_separacion")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    im = ax[0].imshow(cargas.values, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(4):
        for j in range(4):
            ax[0].text(j, i, f"{cargas.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax[0].set_xticks(range(4), [f"PC{i + 1}\n({v:.0%})" for i, v in enumerate(pca.explained_variance_ratio_)])
    ax[0].set_yticks(range(4), FISICAS)
    ax[0].grid(False)
    ax[0].set_title("Cargas (loadings) del PCA")
    fig.colorbar(im, ax=ax[0], shrink=0.8)
    mejor = int(sep["auc_nominal_vs_elevada"].idxmax())
    otro = 1 if mejor != 1 else 0
    rng = np.random.default_rng(1)
    idx = rng.choice(len(S), 15_000, replace=False)
    for k, col in zip(range(3), [PALETA[2], PALETA[4], PALETA[1]]):
        m = base[OBJ].to_numpy()[idx] == k
        ax[1].scatter(S[idx][m, mejor], S[idx][m, otro], s=2, alpha=0.35, color=col, label=CLASES[k])
    for v, (a, b) in zip(FISICAS, pca.components_[[mejor, otro]].T):
        ax[1].arrow(0, 0, a * 3, b * 3, color="black", width=0.02, head_width=0.12)
        ax[1].text(a * 3.4, b * 3.4, v, fontsize=7, ha="center")
    ax[1].set(title="Biplot: lecturas por estado de carga", xlabel=f"PC{mejor + 1}", ylabel=f"PC{otro + 1}")
    ax[1].legend(fontsize=7, markerscale=4)
    for k, col in zip(range(3), [PALETA[2], PALETA[4], PALETA[1]]):
        ax[2].hist(S[base[OBJ].to_numpy() == k, mejor], bins=60, density=True, alpha=0.5, color=col, label=CLASES[k])
    ax[2].set(title=f"Distribución de PC{mejor + 1} por clase (AUC nominal vs elevada = {sep['auc_nominal_vs_elevada'].max():.3f})",
              xlabel=f"PC{mejor + 1}")
    ax[2].title.set_fontsize(8)
    ax[2].legend(fontsize=7)
    guardar_figura(fig, ETAPA, "c2_pca", "Red eléctrica (C2): cargas del PCA físico y separación entre carga nominal y elevada")

    # ---------------------------------------------------------------- C3 infraestructura
    pre05 = te["pre_2005"].to_numpy() == 1
    c3_err = []
    for nm in modelos:
        for g, m in [("Antes de 2005", pre05), ("2005 o posterior", ~pre05)]:
            c3_err.append({"modelo": nm, "grupo": g, "n": int(m.sum()),
                           "tasa_error": float((pred[nm][m] != yte[m]).mean()),
                           "recall_clase2": float(recall_score(yte[m] == 2, pred[nm][m] == 2, zero_division=0)),
                           "error_en_clase2_real": float((pred[nm][m & (yte == 2)] != 2).mean())})
    c3_err = pd.DataFrame(c3_err)
    tab = pd.crosstab(completo["pre_2005"], completo[OBJ] == 2)
    chi2, pval, _, _ = chi2_contingency(tab)
    freq = completo.groupby("pre_2005")[OBJ].agg(tasa_critica=lambda s: (s == 2).mean(),
                                                 tasa_elevada_o_mas=lambda s: (s >= 1).mean(), lecturas="size").reset_index()
    freq["grupo"] = freq["pre_2005"].map({1: "Antes de 2005", 0: "2005 o posterior"})
    por_sub = completo.groupby(["substation_id", "anio_instalacion", "pre_2005", "zona"])[OBJ].apply(lambda s: (s == 2).mean()).reset_index(name="tasa_critica")
    # Comparación controlando por zona (la zona determina gran parte del consumo)
    por_zona = completo.groupby(["zona", "pre_2005"])[OBJ].apply(lambda s: (s == 2).mean()).unstack()
    por_zona.columns = ["2005 o posterior", "Antes de 2005"]
    n_sub_zona = por_sub.groupby(["zona", "pre_2005"]).size().unstack(fill_value=0)
    n_sub_zona.columns = ["subestaciones_modernas", "subestaciones_pre_2005"]
    por_zona = por_zona.join(n_sub_zona)
    guardar_tabla(c3_err.round(4), "red_c3_error")
    guardar_tabla(freq.round(4), "red_c3_frecuencia")
    guardar_tabla(por_zona.round(4).reset_index(), "red_c3_por_zona")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    piv = c3_err.pivot(index="modelo", columns="grupo", values="tasa_error")[["Antes de 2005", "2005 o posterior"]]
    piv.plot(kind="bar", ax=ax[0], color=[PALETA[1], PALETA[0]])
    ax[0].set(title="Tasa de error de clasificación (prueba)", ylabel="Error", xlabel="")
    ax[0].tick_params(axis="x", rotation=0, labelsize=7)
    for cont in ax[0].containers:
        ax[0].bar_label(cont, fmt="%.3f", fontsize=6)
    pz = por_zona[["Antes de 2005", "2005 o posterior"]] * 100
    pz.plot(kind="bar", ax=ax[1], color=[PALETA[1], PALETA[0]])
    ax[1].set(title="% lecturas en sobrecarga crítica por zona", ylabel="% clase 2", xlabel="")
    ax[1].tick_params(axis="x", rotation=20, labelsize=7)
    for g, col, nm in [(1, PALETA[1], "Antes de 2005"), (0, PALETA[0], "2005 o posterior")]:
        d = por_sub[por_sub["pre_2005"] == g]
        ax[2].scatter(d["anio_instalacion"], d["tasa_critica"] * 100, color=col, s=14, label=nm, alpha=0.8)
    ax[2].set(title="Tasa crítica por subestación", xlabel="Año de instalación", ylabel="% clase 2")
    ax[2].legend(fontsize=7)
    guardar_figura(fig, ETAPA, "c3_infraestructura", "Red eléctrica (C3): error de clasificación y frecuencia de eventos críticos según antigüedad")

    guardar_metricas("red", {
        "tamanos": {"train": len(ytr), "val": len(yva), "test": len(yte)},
        "metricas_test": metricas, "convergencia": {"lr": info_lr, "xgb": info_xgb, "red": info_nn},
        "c1": c1, "c1_umbral_clase2": u_c2,
        "c2_cargas": cargas.round(4).reset_index(), "c2_varianza": pca.explained_variance_ratio_, "c2_separacion": sep,
        "c2_direccion": direccion, "c2_auc_direccion": auc_direccion, "c2_corr_max_entre_fisicas": corr_max,
        "c3_error": c3_err, "c3_frecuencia": freq, "c3_chi2": {"chi2": chi2, "p_valor": pval},
        "c3_por_zona": por_zona.reset_index(),
        "c3_subestaciones": {"pre_2005": int((por_sub["pre_2005"] == 1).sum()), "modernas": int((por_sub["pre_2005"] == 0).sum())},
    })


if __name__ == "__main__":
    ejecutar()
