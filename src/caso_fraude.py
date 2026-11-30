"""Caso A - Detección de fraude (fintech_fraud.db).

Preguntas:
  A1. Umbral operativo que capture >= 80% del fraude con FPR < 1.5%.
  A2. Mejora de PR-AUC de LR -> XGBoost / Red neuronal e interacciones que la explican.
  A3. Época en la que la red neuronal empieza a sobreajustar el ruido de etiqueta (~1.5%).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config as C
from .modelos import (dividir, entrenar_logistica, entrenar_red_neuronal, entrenar_xgboost, evaluar_binario,
                      grafica_convergencia, grafica_matrices_confusion, muestra_estratificada, preparar)
from .utils import PALETA, cronometro, guardar_figura, guardar_metricas, guardar_tabla, reiniciar_manifiesto

ETAPA = "fraude"
OBJ = "is_fraud"
NUM = ["log_monto", "intentos_pin", "hora", "madrugada", "dia_semana", "fin_semana", "edad", "log_ingreso",
       "score_buro", "antiguedad_meses", "riesgo_historico", "n_tx_cliente", "ratio_monto_cliente",
       "log_min_desde_tx_previa", "n_tx_comercio", "mcc_alto_riesgo"]
CAT = ["moneda", "dispositivo", "segmento", "categoria_mcc", "pais"]
META_FPR = 0.015
META_RECALL = 0.80


def cargar():
    df = pd.read_parquet(C.DIR_LIMPIOS / "fraude.parquet")
    df["log_min_desde_tx_previa"] = np.log1p(df["min_desde_tx_previa"])
    return muestra_estratificada(df, OBJ, C.MUESTRA_FRAUDE)


def barrido_umbrales(y, p):
    filas = []
    pos, neg = (y == 1).sum(), (y == 0).sum()
    for u in np.round(np.arange(0.01, 1.0, 0.01), 2):
        pred = p >= u
        tp = (pred & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        filas.append({"umbral": u, "recall": tp / pos, "fpr": fp / neg,
                      "precision": tp / max(pred.sum(), 1)})
    return pd.DataFrame(filas)


def analizar_umbral(nombre, yva, pva, yte, pte):
    """Elige el umbral en validación y lo confirma en prueba."""
    bv = barrido_umbrales(yva, pva)
    bt = barrido_umbrales(yte, pte)
    factibles = bv[(bv["recall"] >= META_RECALL) & (bv["fpr"] < META_FPR)]
    if len(factibles):
        u = float(factibles.sort_values("fpr").iloc[0]["umbral"])
        criterio = "cumple ambas metas"
    else:
        # Mejor compromiso: máximo recall respetando FPR < 1.5%
        ok = bv[bv["fpr"] < META_FPR]
        u = float(ok.sort_values("recall", ascending=False).iloc[0]["umbral"])
        criterio = "no existe umbral que cumpla ambas metas; se maximiza recall con FPR < 1.5%"
    fila_te = bt[np.isclose(bt["umbral"], u)].iloc[0]
    con_recall = bv[bv["recall"] >= META_RECALL]
    u80 = float(con_recall["umbral"].max()) if len(con_recall) else None
    return {"modelo": nombre, "umbral_elegido": u, "criterio": criterio,
            "test_recall": float(fila_te["recall"]), "test_fpr": float(fila_te["fpr"]),
            "test_precision": float(fila_te["precision"]),
            "umbral_max_con_recall_80": u80,
            "fpr_en_umbral_recall_80": float(bt[np.isclose(bt["umbral"], u80)].iloc[0]["fpr"]) if u80 else None,
            "en_0.65": bt[np.isclose(bt["umbral"], 0.65)].iloc[0][["recall", "fpr", "precision"]].to_dict(),
            "en_0.82": bt[np.isclose(bt["umbral"], 0.82)].iloc[0][["recall", "fpr", "precision"]].to_dict(),
            "factibles_en_validacion": int(len(factibles))}, bt


def techo_por_ruido(df_tasa_fraude, tasa_ruido=0.015):
    """Recall máximo alcanzable si ~1.5% de TODAS las etiquetas se invirtieron al azar.

    Las legítimas convertidas en 'fraude' son impredecibles; un modelo perfecto sobre el
    fraude verdadero solo las detectaría a la tasa de FPR permitida.
    """
    pi = df_tasa_fraude
    verdadero = (pi - tasa_ruido * 1) / (1 - 2 * tasa_ruido)          # prevalencia antes del ruido
    fraude_real_etiquetado = verdadero * (1 - tasa_ruido)
    legit_invertida = (1 - verdadero) * tasa_ruido
    return {"prevalencia_observada": pi, "prevalencia_real_estimada": verdadero,
            "proporcion_etiquetas_fraude_que_son_ruido": legit_invertida / pi,
            "recall_maximo_teorico_con_fpr_1.5%": (fraude_real_etiquetado + legit_invertida * META_FPR) / pi}


def interacciones_shap(modelo_xgb, Xte, nombres, n=4000):
    """Valores SHAP de interacción de XGBoost (pred_interactions) agregados por variable original."""
    rng = np.random.default_rng(C.SEMILLA)
    idx = rng.choice(len(Xte), size=min(n, len(Xte)), replace=False)
    booster = modelo_xgb.get_booster()
    dm = xgb.DMatrix(Xte[idx], feature_names=[f"f{i}" for i in range(Xte.shape[1])])
    booster.feature_names = [f"f{i}" for i in range(Xte.shape[1])]
    inter = booster.predict(dm, pred_interactions=True, iteration_range=(0, modelo_xgb.best_iteration + 1))
    inter = np.abs(inter[:, :-1, :-1]).mean(0)
    # Agrupar columnas one-hot a su variable original
    grupo = []
    for nm in nombres:
        base = next((c for c in CAT if nm.startswith(c + "_")), nm)
        grupo.append(base)
    grupos = list(dict.fromkeys(grupo))
    g_idx = {g: [i for i, x in enumerate(grupo) if x == g] for g in grupos}
    M = pd.DataFrame(0.0, index=grupos, columns=grupos)
    for a in grupos:
        for b in grupos:
            M.loc[a, b] = inter[np.ix_(g_idx[a], g_idx[b])].sum()
    pares = []
    for i, a in enumerate(grupos):
        for b in grupos[i + 1:]:
            pares.append({"variable_1": a, "variable_2": b, "interaccion_media_abs": 2 * M.loc[a, b]})
    pares = pd.DataFrame(pares).sort_values("interaccion_media_abs", ascending=False).reset_index(drop=True)
    efectos = pd.Series(np.diag(M), index=grupos).sort_values(ascending=False)
    return pares, efectos, M


def ejecutar():
    reiniciar_manifiesto(ETAPA)
    df = cargar()
    tr, va, te = dividir(df, OBJ)
    pre, nombres, (Xtr, ytr), (Xva, yva), (Xte, yte) = preparar(tr, va, te, NUM, CAT, OBJ)
    print(f"Fraude: train={Xtr.shape}, val={Xva.shape}, test={Xte.shape}, tasa={ytr.mean():.4f}")

    lr, curva_lr, info_lr = entrenar_logistica(Xtr, ytr, Xva, yva)
    xg, curva_xgb, info_xgb = entrenar_xgboost(Xtr, ytr, Xva, yva, 2)
    nn, hist, info_nn = entrenar_red_neuronal(Xtr, ytr, Xva, yva, np.array([0, 1]))

    modelos = {"Regresión Logística": lr, "XGBoost": xg, "Red Neuronal": nn}
    p_va = {k: m.predict_proba(Xva)[:, 1] for k, m in modelos.items()}
    p_te = {k: m.predict_proba(Xte)[:, 1] for k, m in modelos.items()}
    metricas = {k: evaluar_binario(yte, p) for k, p in p_te.items()}
    tabla = pd.DataFrame(metricas).T.reset_index().rename(columns={"index": "modelo"})
    guardar_tabla(tabla.round(4), "fraude_metricas_test")

    fig = grafica_convergencia(curva_lr, curva_xgb, hist, info_xgb, info_nn,
                               "Fraude: convergencia de los tres modelos")
    guardar_figura(fig, ETAPA, "convergencia", "Fraude: curvas de convergencia (LR, XGBoost y Red Neuronal)")

    # ---------------------------------------------------------------- A1 umbral operativo
    umbrales, barridos = [], {}
    for k in modelos:
        r, bt = analizar_umbral(k, yva, p_va[k], yte, p_te[k])
        umbrales.append(r)
        barridos[k] = bt
    techo = techo_por_ruido(float(df[OBJ].mean()))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for a, (k, bt) in zip(axs, barridos.items()):
        a.plot(bt["umbral"], bt["recall"], color=PALETA[0], label="Recall (fraude capturado)")
        a.plot(bt["umbral"], bt["fpr"] * 10, color=PALETA[1], label="FPR x10 (legítimos bloqueados)")
        a.axhline(META_RECALL, color=PALETA[0], ls=":", lw=0.9)
        a.axhline(META_FPR * 10, color=PALETA[1], ls=":", lw=0.9)
        u = next(r["umbral_elegido"] for r in umbrales if r["modelo"] == k)
        a.axvline(u, color="black", ls="--", lw=0.9, label=f"Umbral elegido = {u:.2f}")
        for v in (0.65, 0.82):
            a.axvline(v, color="gray", ls="-", lw=0.5, alpha=0.6)
        a.set(title=k, xlabel="Umbral de probabilidad", ylim=(0, 1.05))
        a.legend(fontsize=6.5)
    axs[0].set_ylabel("Tasa")
    guardar_figura(fig, ETAPA, "a1_umbrales", "Fraude (A1): recall y tasa de falsos positivos según el umbral",
                   "Líneas punteadas = metas (recall 80%, FPR 1.5%; la FPR está multiplicada por 10). "
                   "Líneas grises = umbrales 0.65 y 0.82.")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for (k, p), col in zip(p_te.items(), PALETA):
        fpr, tpr, _ = roc_curve(yte, p)
        ax[0].plot(fpr, tpr, color=col, label=f"{k} (AUC={metricas[k]['roc_auc']:.3f})")
        pr, rc, _ = precision_recall_curve(yte, p)
        ax[1].plot(rc, pr, color=col, label=f"{k} (PR-AUC={metricas[k]['pr_auc']:.3f})")
    ax[0].axvline(META_FPR, color="gray", ls=":")
    ax[0].axhline(META_RECALL, color="gray", ls=":")
    ax[0].set(title="Curva ROC", xlabel="FPR", ylabel="Recall (TPR)", xlim=(0, 0.2))
    ax[1].axhline(yte.mean(), color="gray", ls=":", label=f"Azar ({yte.mean():.3f})")
    ax[1].set(title="Curva Precision-Recall", xlabel="Recall", ylabel="Precision")
    for a in ax:
        a.legend(fontsize=7)
    guardar_figura(fig, ETAPA, "a2_roc_pr", "Fraude (A1/A2): curvas ROC (zoom FPR < 20%) y Precision-Recall en prueba")

    mats = {}
    for r in umbrales:
        pred = (p_te[r["modelo"]] >= r["umbral_elegido"]).astype(int)
        mats[f"{r['modelo']} (u={r['umbral_elegido']:.2f})"] = pd.crosstab(yte, pred).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
    fig = grafica_matrices_confusion(mats, ["Legítima", "Fraude"], "Fraude: matrices de confusión con el umbral operativo")
    guardar_figura(fig, ETAPA, "matrices_confusion", "Fraude: matrices de confusión en prueba con el umbral operativo elegido")

    # ---------------------------------------------------------------- A2 no linealidad
    base = metricas["Regresión Logística"]["pr_auc"]
    mejora = {k: {"pr_auc": metricas[k]["pr_auc"], "mejora_absoluta": metricas[k]["pr_auc"] - base,
                  "mejora_relativa_%": (metricas[k]["pr_auc"] / base - 1) * 100} for k in modelos}
    with cronometro("SHAP de interacción XGBoost"):
        pares, efectos, M = interacciones_shap(xg, Xte, nombres)
    guardar_tabla(pares.head(15).round(5), "fraude_a2_interacciones_shap")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    top = pares.head(10).iloc[::-1]
    ax[0].barh(top["variable_1"] + " x " + top["variable_2"], top["interaccion_media_abs"], color=PALETA[3])
    ax[0].set(title="Top 10 interacciones (SHAP de XGBoost)", xlabel="|valor SHAP de interacción| medio (log-odds)")
    ax[0].tick_params(axis="y", labelsize=7)
    ef = efectos.head(12).iloc[::-1]
    ax[1].barh(ef.index, ef.values, color=PALETA[0])
    ax[1].set(title="Efectos principales (diagonal SHAP)", xlabel="|valor SHAP| medio (log-odds)")
    ax[1].tick_params(axis="y", labelsize=7)
    guardar_figura(fig, ETAPA, "a2_interacciones", "Fraude (A2): interacciones y efectos principales según SHAP de XGBoost")

    # Tabla empírica: monto alto x madrugada x MCC de alto riesgo x intentos de PIN
    full = te.copy()
    full["monto_alto"] = (full["log_monto"] >= df["log_monto"].quantile(0.90)).astype(int)
    full["pin_fallido"] = (full["intentos_pin"] >= 1).astype(int)
    for k in modelos:
        full[f"p_{k}"] = p_te[k]
    combo = (full.groupby(["monto_alto", "madrugada", "mcc_alto_riesgo", "pin_fallido"])
             .agg(n=(OBJ, "size"), tasa_fraude=(OBJ, "mean"),
                  **{f"prob_{k}": (f"p_{k}", "mean") for k in modelos}).reset_index())
    guardar_tabla(combo.round(4), "fraude_a2_combinaciones")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    combo["etiqueta"] = combo.apply(lambda r: f"M{int(r.monto_alto)}-N{int(r.madrugada)}-R{int(r.mcc_alto_riesgo)}-P{int(r.pin_fallido)}", axis=1)
    combo = combo.sort_values("tasa_fraude")
    x = np.arange(len(combo))
    ax.bar(x, combo["tasa_fraude"], color="lightgray", label="Tasa real de fraude")
    for k, col in zip(modelos, PALETA):
        ax.plot(x, combo[f"prob_{k}"], "o-", ms=3, color=col, label=f"Prob. media {k}")
    ax.set_xticks(x, combo["etiqueta"], rotation=70, fontsize=6.5)
    ax.set(ylabel="Probabilidad / tasa", title="Tasa de fraude por combinación de factores de riesgo")
    ax.legend(fontsize=7)
    guardar_figura(fig, ETAPA, "a2_combinaciones",
                   "Fraude (A2): tasa real vs. probabilidad predicha por combinación de factores",
                   "Código: M = monto alto (decil superior), N = madrugada (01-05 h), R = MCC de alto riesgo "
                   "(Cripto, Gaming, Electrónica), P = al menos un intento de PIN fallido; 1 = presente.")

    # ---------------------------------------------------------------- A3 ruido de etiqueta
    hist.to_csv(C.DIR_TABLAS / "fraude_historia_red.csv", index=False)
    grafica_a3(hist, info_nn)

    guardar_metricas("fraude", {
        "tamanos": {"train": len(ytr), "val": len(yva), "test": len(yte)},
        "metricas_test": metricas, "convergencia": {"lr": info_lr, "xgb": info_xgb, "red": info_nn},
        "curva_lr": curva_lr, "a1_umbrales": umbrales, "a1_techo_ruido": techo,
        "a2_mejora_pr_auc": mejora, "a2_top_interacciones": pares.head(10),
        "a2_efectos_principales": efectos.head(10).to_dict(),
        "a2_combinaciones": combo.drop(columns="etiqueta"),
        "a3_historia_resumen": resumen_historia(hist),
    })


def resumen_historia(hist):
    filas = sorted(set([0, 1, 2, 3, 4, 9, 19, 29, 49] + list(range(49, len(hist), 10))))
    return hist.iloc[[i for i in filas if i < len(hist)]]


def grafica_a3(hist, info_nn):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    ax[0].plot(hist["epoca"], hist["train_loss"], color=PALETA[0], label="train_loss")
    ax[0].plot(hist["epoca"], hist["val_loss"], color=PALETA[1], label="val_loss")
    ax[0].axvline(info_nn["epoca_inicio_sobreajuste"], color="black", ls="--",
                  label=f"Inicio de divergencia = época {info_nn['epoca_inicio_sobreajuste']}")
    ax[0].axvline(info_nn["epoca_optima"], color="gray", ls=":", label=f"Mín. val_loss = época {info_nn['epoca_optima']}")
    ax[0].set(title="Pérdidas de la red neuronal por época", xlabel="Época", ylabel="Log-loss")
    ax[0].legend(fontsize=7)
    ax[1].plot(hist["epoca"], hist["val_loss"] - hist["train_loss"], color=PALETA[3], label="Brecha val - train")
    ax2 = ax[1].twinx()
    ax2.plot(hist["epoca"], hist["val_pr_auc"], color=PALETA[2], label="PR-AUC validación")
    ax2.set_ylabel("PR-AUC validación")
    ax2.grid(False)
    ax[1].axvline(info_nn["epoca_inicio_sobreajuste"], color="black", ls="--")
    ax[1].set(title="Brecha de generalización", xlabel="Época", ylabel="val_loss - train_loss")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=7)
    guardar_figura(fig, ETAPA, "a3_sobreajuste", "Fraude (A3): divergencia entre train_loss y val_loss de la red neuronal")


if __name__ == "__main__":
    ejecutar()
