"""Caso B - Abandono de clientes (ecommerce_churn_ltv.db).

Preguntas:
  B1. Variables de navegación y logística que mejor separan Riesgo Medio (1) de Riesgo Alto (2).
  B2. Varianza explicada por los primeros 5 componentes principales y degradación del Macro F1
      de LR frente a XGBoost al entrenar solo con esos componentes.
  B3. Canal de adquisición con mayor tasa de falsos negativos en abandono alto.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

from . import config as C
from .modelos import (dividir, entrenar_logistica, entrenar_red_neuronal, entrenar_xgboost, evaluar_multiclase,
                      grafica_convergencia, grafica_matrices_confusion, muestra_estratificada, preparar)
from .utils import PALETA, cronometro, guardar_figura, guardar_metricas, guardar_tabla, reiniciar_manifiesto

ETAPA = "churn"
OBJ = "riesgo_abandono"
CLASES = ["Riesgo Bajo", "Riesgo Medio", "Riesgo Alto"]
NAVEGACION = ["tasa_rebote", "duracion_promedio_sesion", "paginas_promedio", "n_sesiones"]
LOGISTICA = ["dias_envio", "dias_envio_max", "tasa_devoluciones", "calificacion_promedio"]
NUM = ["edad", "suscripcion_prime"] + NAVEGACION + LOGISTICA + [
    "n_ordenes", "log_gasto_total", "ticket_promedio", "sin_compras", "sin_sesiones", "ordenes_por_sesion"]
CAT = ["canal_adquisicion", "os_principal"]
CANALES = ["Social_Ads", "Paid_Search", "Organico", "Email", "Referido"]


def cargar():
    df = pd.read_parquet(C.DIR_LIMPIOS / "churn.parquet")
    df["log_gasto_total"] = np.log1p(df["gasto_total"])
    return muestra_estratificada(df, OBJ, C.MUESTRA_CHURN)


def b1_transicion(tr, te):
    """Discriminación entre clase 1 y clase 2."""
    sub_tr = tr[tr[OBJ].isin([1, 2])]
    sub_te = te[te[OBJ].isin([1, 2])]
    filas = []
    for v in NAVEGACION + LOGISTICA:
        x = sub_te[v].fillna(sub_tr[v].median())
        auc = roc_auc_score(sub_te[OBJ] == 2, x)
        a, b = sub_te.loc[sub_te[OBJ] == 1, v], sub_te.loc[sub_te[OBJ] == 2, v]
        d = (b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2)
        filas.append({"variable": v, "grupo": "Navegación" if v in NAVEGACION else "Logística",
                      "media_riesgo_medio": a.mean(), "media_riesgo_alto": b.mean(),
                      "d_cohen": d, "auc_univariada": max(auc, 1 - auc),
                      "direccion": "mayor en Alto" if auc >= 0.5 else "menor en Alto"})
    uni = pd.DataFrame(filas).sort_values("auc_univariada", ascending=False).reset_index(drop=True)

    # Modelos 1 vs 2 por bloque de variables
    def ajustar(cols):
        med = sub_tr[cols].median()
        Xa, Xb = sub_tr[cols].fillna(med), sub_te[cols].fillna(med)
        mu, sd = Xa.mean(), Xa.std()
        m = LogisticRegression(max_iter=C.LR_MAX_ITER).fit((Xa - mu) / sd, sub_tr[OBJ] == 2)
        p = m.predict_proba((Xb - mu) / sd)[:, 1]
        return roc_auc_score(sub_te[OBJ] == 2, p), dict(zip(cols, m.coef_[0]))
    bloques = {"Solo navegación (tasa_rebote, duracion_promedio_sesion)": ["tasa_rebote", "duracion_promedio_sesion"],
               "Solo logística (dias_envio, tasa_devoluciones)": ["dias_envio", "tasa_devoluciones"],
               "Las 4 variables combinadas": ["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones"],
               "Navegación + logística completas (8 variables)": NAVEGACION + LOGISTICA}
    res_bloques = {}
    for k, cols in bloques.items():
        auc, coef = ajustar(cols)
        res_bloques[k] = {"auc": auc, "coeficientes_estandarizados": coef}

    # Importancia por ganancia de un XGBoost binario 1 vs 2
    cols = NAVEGACION + LOGISTICA
    xg = XGBClassifier(n_estimators=C.XGB_N_ESTIMATORS, learning_rate=C.XGB_LEARNING_RATE, max_depth=4,
                       tree_method="hist", n_jobs=-1, random_state=C.SEMILLA, early_stopping_rounds=C.XGB_EARLY_STOPPING,
                       eval_metric="logloss")
    corte = int(len(sub_tr) * 0.85)
    xg.fit(sub_tr[cols].iloc[:corte], sub_tr[OBJ].iloc[:corte] == 2,
           eval_set=[(sub_tr[cols].iloc[corte:], sub_tr[OBJ].iloc[corte:] == 2)], verbose=False)
    gan = xg.get_booster().get_score(importance_type="gain")
    imp = pd.Series({c: gan.get(c, 0.0) for c in cols})
    imp = (imp / imp.sum()).sort_values(ascending=False)
    auc_xgb = roc_auc_score(sub_te[OBJ] == 2, xg.predict_proba(sub_te[cols])[:, 1])
    return uni, res_bloques, imp, auc_xgb, sub_te


def ejecutar():
    reiniciar_manifiesto(ETAPA)
    df = cargar()
    tr, va, te = dividir(df, OBJ)
    pre, nombres, (Xtr, ytr), (Xva, yva), (Xte, yte) = preparar(tr, va, te, NUM, CAT, OBJ)
    print(f"Churn: train={Xtr.shape}, val={Xva.shape}, test={Xte.shape}")

    lr, curva_lr, info_lr = entrenar_logistica(Xtr, ytr, Xva, yva)
    xg, curva_xgb, info_xgb = entrenar_xgboost(Xtr, ytr, Xva, yva, 3)
    nn, hist, info_nn = entrenar_red_neuronal(Xtr, ytr, Xva, yva, np.array([0, 1, 2]))
    modelos = {"Regresión Logística": lr, "XGBoost": xg, "Red Neuronal": nn}
    proba = {k: m.predict_proba(Xte) for k, m in modelos.items()}
    metricas = {k: evaluar_multiclase(yte, p, CLASES) for k, p in proba.items()}
    tabla = pd.DataFrame([{"modelo": k, "accuracy": v["accuracy"], "f1_macro": v["f1_macro"],
                           "f1_ponderado": v["f1_ponderado"], "log_loss": v["log_loss"],
                           **{f"recall_{c}": v["por_clase"][c]["recall"] for c in CLASES}}
                          for k, v in metricas.items()])
    guardar_tabla(tabla.round(4), "churn_metricas_test")

    fig = grafica_convergencia(curva_lr, curva_xgb, hist, info_xgb, info_nn, "Abandono: convergencia de los tres modelos")
    guardar_figura(fig, ETAPA, "convergencia", "Abandono: curvas de convergencia (LR, XGBoost y Red Neuronal)")
    fig = grafica_matrices_confusion({k: v["matriz_confusion"] for k, v in metricas.items()},
                                     ["Bajo", "Medio", "Alto"], "Abandono: matrices de confusión (prueba)")
    guardar_figura(fig, ETAPA, "matrices_confusion", "Abandono: matrices de confusión de los tres modelos en prueba")

    # ---------------------------------------------------------------- B1
    with cronometro("B1 transición medio -> alto"):
        uni, bloques, imp, auc_xgb12, sub_te = b1_transicion(tr, te)
    guardar_tabla(uni.round(4), "churn_b1_univariado")
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
    colores = [PALETA[0] if g == "Navegación" else PALETA[1] for g in uni["grupo"]]
    axs[0].barh(uni["variable"][::-1], uni["auc_univariada"][::-1], color=colores[::-1])
    axs[0].axvline(0.5, color="gray", ls=":")
    axs[0].set(title="AUC univariada: Riesgo Medio vs Alto", xlabel="AUC (azul = navegación, naranja = logística)", xlim=(0.45, None))
    axs[1].barh(imp.index[::-1], imp.values[::-1] * 100,
                color=[PALETA[0] if v in NAVEGACION else PALETA[1] for v in imp.index[::-1]])
    axs[1].set(title=f"Importancia (ganancia) XGBoost 1 vs 2 (AUC={auc_xgb12:.3f})", xlabel="% de ganancia total")
    guardar_figura(fig, ETAPA, "b1_discriminacion", "Abandono (B1): poder discriminante entre Riesgo Medio y Riesgo Alto")
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
    for a, v in zip(axs, ["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones"]):
        lo, hi = sub_te[v].quantile([0.01, 0.99])
        for k, col, nm in [(1, PALETA[1], "Medio (1)"), (2, PALETA[2], "Alto (2)")]:
            a.hist(sub_te.loc[sub_te[OBJ] == k, v].dropna().clip(lo, hi), bins=30, density=True, alpha=0.55, color=col, label=nm)
        a.set_title(v, fontsize=9)
        a.legend(fontsize=7)
    guardar_figura(fig, ETAPA, "b1_distribuciones", "Abandono (B1): distribución de las cuatro variables clave en Riesgo Medio vs Alto")

    # ---------------------------------------------------------------- B2 PCA
    with cronometro("B2 PCA"):
        n_num = len(NUM)
        pca_full = PCA(random_state=C.SEMILLA).fit(Xtr[:, :n_num])
        var = pca_full.explained_variance_ratio_
        pca5 = PCA(n_components=5, random_state=C.SEMILLA).fit(Xtr[:, :n_num])
        Ztr, Zva, Zte = (pca5.transform(X[:, :n_num]) for X in (Xtr, Xva, Xte))
        lr_p = LogisticRegression(max_iter=C.LR_MAX_ITER).fit(Ztr, ytr)
        xg_p, _, info_xgb_p = entrenar_xgboost(Ztr, ytr, Zva, yva, 3)
        f1 = {
            "Regresión Logística": {"completo": metricas["Regresión Logística"]["f1_macro"],
                                    "pca5": f1_score(yte, lr_p.predict(Zte), average="macro")},
            "XGBoost": {"completo": metricas["XGBoost"]["f1_macro"],
                        "pca5": f1_score(yte, xg_p.predict(Zte), average="macro")},
        }
        for k in f1:
            f1[k]["degradacion_absoluta"] = f1[k]["completo"] - f1[k]["pca5"]
            f1[k]["degradacion_relativa_%"] = (1 - f1[k]["pca5"] / f1[k]["completo"]) * 100
        cargas = pd.DataFrame(pca5.components_.T, index=NUM, columns=[f"PC{i + 1}" for i in range(5)])
    guardar_tabla(cargas.round(3).reset_index().rename(columns={"index": "variable"}), "churn_b2_cargas_pca")
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    k = np.arange(1, len(var) + 1)
    axs[0].bar(k, var * 100, color=[PALETA[1] if i <= 5 else PALETA[0] for i in k])
    axs[0].plot(k, np.cumsum(var) * 100, "o-", color="black", ms=3, label="Acumulada")
    axs[0].axvline(5.5, color="gray", ls=":")
    axs[0].set(title=f"Varianza explicada (5 CP = {var[:5].sum():.1%})", xlabel="Componente", ylabel="% varianza")
    axs[0].legend(fontsize=7)
    x = np.arange(2)
    for i, (nm, col) in enumerate([("completo", PALETA[0]), ("pca5", PALETA[1])]):
        vals = [f1["Regresión Logística"][nm], f1["XGBoost"][nm]]
        axs[1].bar(x + (i - 0.5) * 0.38, vals, 0.38, color=col, label="Variables completas" if nm == "completo" else "Solo 5 CP")
        for xi, v in zip(x, vals):
            axs[1].text(xi + (i - 0.5) * 0.38, v + 0.005, f"{v:.3f}", ha="center", fontsize=7)
    axs[1].set_xticks(x, ["Regresión Logística", "XGBoost"])
    axs[1].set(title="Macro F1 en prueba", ylim=(0, 1))
    axs[1].legend(fontsize=7)
    im = axs[2].imshow(cargas.values, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    axs[2].set_yticks(range(len(NUM)), NUM, fontsize=6)
    axs[2].set_xticks(range(5), cargas.columns)
    axs[2].grid(False)
    axs[2].set_title("Cargas (loadings) de los 5 CP")
    fig.colorbar(im, ax=axs[2], shrink=0.8)
    guardar_figura(fig, ETAPA, "b2_pca", "Abandono (B2): varianza explicada por PCA y Macro F1 con 5 componentes")

    # ---------------------------------------------------------------- B3 FN por canal
    filas = []
    for nm, p in proba.items():
        pred = p.argmax(1)
        for canal in CANALES + ["Desconocido"]:
            m = (te["canal_adquisicion"].to_numpy() == canal) & (yte == 2)
            if m.sum() == 0:
                continue
            filas.append({"modelo": nm, "canal": canal, "n_alto_real": int(m.sum()),
                          "tasa_falsos_negativos": float((pred[m] != 2).mean()),
                          "fn_predicho_medio": float((pred[m] == 1).mean()),
                          "fn_predicho_bajo": float((pred[m] == 0).mean())})
    fn = pd.DataFrame(filas)
    guardar_tabla(fn.round(4), "churn_b3_falsos_negativos_canal")
    piv = fn.pivot(index="canal", columns="modelo", values="tasa_falsos_negativos").reindex(CANALES + ["Desconocido"])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    piv.plot(kind="bar", ax=ax, color=PALETA[:3])
    ax.set(title="Tasa de falsos negativos en Riesgo Alto por canal de adquisición", ylabel="FN / Riesgo Alto real", xlabel="")
    ax.tick_params(axis="x", rotation=0)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=6)
    guardar_figura(fig, ETAPA, "b3_fn_canal", "Abandono (B3): tasa de falsos negativos en abandono alto por canal y modelo")
    # Perfil del canal: ¿por qué falla?
    perfil = (te[te[OBJ] == 2].groupby("canal_adquisicion")[NAVEGACION + LOGISTICA + ["suscripcion_prime", "n_ordenes"]]
              .mean().round(3).reset_index())
    guardar_tabla(perfil, "churn_b3_perfil_alto_por_canal")
    tasa_alto = (te.groupby("canal_adquisicion")[OBJ].apply(lambda s: (s == 2).mean())).to_dict()

    guardar_metricas("churn", {
        "tamanos": {"train": len(ytr), "val": len(yva), "test": len(yte)},
        "metricas_test": metricas, "convergencia": {"lr": info_lr, "xgb": info_xgb, "red": info_nn},
        "b1_univariado": uni, "b1_bloques": bloques, "b1_importancia_xgb": imp.to_dict(), "b1_auc_xgb_1vs2": auc_xgb12,
        "b2_varianza_5cp": float(var[:5].sum()), "b2_varianza_por_cp": var[:5], "b2_f1": f1,
        "b2_xgb_pca_info": info_xgb_p, "b2_cargas": cargas.round(3).reset_index(),
        "b3_fn": fn, "b3_perfil": perfil, "b3_tasa_alto_por_canal": tasa_alto,
    })


if __name__ == "__main__":
    ejecutar()
