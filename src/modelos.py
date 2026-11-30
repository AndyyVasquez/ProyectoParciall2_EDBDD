"""Fase 3 - Entrenamiento común: Regresión Logística, XGBoost y Red Neuronal (backpropagation).

Criterios de convergencia (según la especificación del proyecto):
  * Regresión logística: max_iter = 300 (rango solicitado 150-300). Se traza la curva de
    pérdida reentrenando con distintos topes de iteraciones.
  * XGBoost: techo de 1,000 árboles (n_estimators) con learning_rate = 0.05 y parada temprana.
  * Red neuronal MLP: entrenamiento época por época (partial_fit = una pasada completa de
    backpropagation con Adam); mínimo 50 épocas y se continúa hasta que la pérdida de
    validación deja de mejorar (paciencia), conservando los pesos de la época óptima.
"""
import copy
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, log_loss, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C
from .utils import PALETA, cronometro

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ----------------------------------------------------------------------------- datos
def muestra_estratificada(df, objetivo, n, semilla=C.SEMILLA):
    if len(df) <= n:
        return df.reset_index(drop=True)
    m, _ = train_test_split(df, train_size=n, stratify=df[objetivo], random_state=semilla)
    return m.reset_index(drop=True)


def dividir(df, objetivo, val=0.15, test=0.15, semilla=C.SEMILLA):
    """Divide en entrenamiento (70%), validación (15%) y prueba (15%) estratificados."""
    tr, tmp = train_test_split(df, test_size=val + test, stratify=df[objetivo], random_state=semilla)
    va, te = train_test_split(tmp, test_size=test / (val + test), stratify=tmp[objetivo], random_state=semilla)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def construir_preprocesador(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="median")),
                          ("escalar", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ], verbose_feature_names_out=False)


def preparar(tr, va, te, num_cols, cat_cols, objetivo):
    pre = construir_preprocesador(num_cols, cat_cols)
    Xtr = pre.fit_transform(tr[num_cols + cat_cols]).astype(np.float32)
    Xva = pre.transform(va[num_cols + cat_cols]).astype(np.float32)
    Xte = pre.transform(te[num_cols + cat_cols]).astype(np.float32)
    nombres = list(pre.get_feature_names_out())
    return pre, nombres, (Xtr, tr[objetivo].to_numpy()), (Xva, va[objetivo].to_numpy()), (Xte, te[objetivo].to_numpy())


# ----------------------------------------------------------------------------- modelos
def entrenar_logistica(Xtr, ytr, Xva, yva):
    """Regresión logística (lbfgs). Curva de pérdida vs. número máximo de iteraciones."""
    curva = []
    with cronometro("Regresión logística: curva de iteraciones"):
        for k in C.LR_PUNTOS_CURVA:
            m = LogisticRegression(max_iter=k, solver="lbfgs", C=1.0)
            m.fit(Xtr, ytr)
            curva.append({"iteraciones": k,
                          "train_loss": log_loss(ytr, m.predict_proba(Xtr), labels=m.classes_),
                          "val_loss": log_loss(yva, m.predict_proba(Xva), labels=m.classes_),
                          "n_iter_real": int(np.max(m.n_iter_))})
    modelo = m  # el último corresponde a max_iter = LR_MAX_ITER
    info = {"max_iter": C.LR_MAX_ITER, "iteraciones_usadas": int(np.max(modelo.n_iter_)),
            "convergio": bool(np.max(modelo.n_iter_) < C.LR_MAX_ITER)}
    return modelo, pd.DataFrame(curva), info


def entrenar_xgboost(Xtr, ytr, Xva, yva, n_clases):
    params = dict(n_estimators=C.XGB_N_ESTIMATORS, learning_rate=C.XGB_LEARNING_RATE,
                  max_depth=C.XGB_MAX_DEPTH, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, tree_method="hist", n_jobs=-1, random_state=C.SEMILLA,
                  early_stopping_rounds=C.XGB_EARLY_STOPPING)
    if n_clases == 2:
        params.update(objective="binary:logistic", eval_metric="logloss")
    else:
        params.update(objective="multi:softprob", num_class=n_clases, eval_metric="mlogloss")
    modelo = XGBClassifier(**params)
    with cronometro("XGBoost (techo 1,000 árboles, lr=0.05)"):
        modelo.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    res = modelo.evals_result()
    metrica = list(res["validation_0"].keys())[0]
    curva = pd.DataFrame({"arboles": np.arange(1, len(res["validation_0"][metrica]) + 1),
                          "train_loss": res["validation_0"][metrica],
                          "val_loss": res["validation_1"][metrica]})
    info = {"n_estimators_techo": C.XGB_N_ESTIMATORS, "learning_rate": C.XGB_LEARNING_RATE,
            "mejor_iteracion": int(modelo.best_iteration) + 1, "arboles_construidos": int(len(curva))}
    return modelo, curva, info


def entrenar_red_neuronal(Xtr, ytr, Xva, yva, clases, max_train_loss=150_000):
    """MLP entrenada por épocas con backpropagation (Adam).

    Regla: se entrenan al menos MLP_MIN_EPOCAS; después se detiene cuando la pérdida de
    validación no mejora en MLP_PACIENCIA épocas. Se devuelven los pesos de la época óptima.
    """
    rng = np.random.default_rng(C.SEMILLA)
    idx = rng.choice(len(Xtr), size=min(max_train_loss, len(Xtr)), replace=False)
    Xtr_eval, ytr_eval = Xtr[idx], ytr[idx]
    mlp = MLPClassifier(hidden_layer_sizes=C.MLP_CAPAS, activation="relu", solver="adam",
                        learning_rate_init=C.MLP_LR, alpha=C.MLP_ALPHA, batch_size=C.MLP_BATCH,
                        shuffle=True, random_state=C.SEMILLA)
    historia, mejor, mejor_loss, sin_mejora = [], None, np.inf, 0
    with cronometro("Red neuronal (backpropagation por épocas)"):
        for epoca in range(1, C.MLP_MAX_EPOCAS + 1):
            mlp.partial_fit(Xtr, ytr, classes=clases)
            p_tr = mlp.predict_proba(Xtr_eval)
            p_va = mlp.predict_proba(Xva)
            fila = {"epoca": epoca,
                    "train_loss": log_loss(ytr_eval, p_tr, labels=clases),
                    "val_loss": log_loss(yva, p_va, labels=clases)}
            if len(clases) == 2:
                fila["val_pr_auc"] = average_precision_score(yva, p_va[:, 1])
            else:
                fila["val_f1_macro"] = f1_score(yva, p_va.argmax(1), average="macro")
            historia.append(fila)
            if fila["val_loss"] < mejor_loss - 1e-5:
                mejor_loss, mejor, sin_mejora = fila["val_loss"], copy.deepcopy(mlp), 0
                mejor_epoca = epoca
            else:
                sin_mejora += 1
            if epoca % 10 == 0:
                print(f"     época {epoca:3d}  train={fila['train_loss']:.4f}  val={fila['val_loss']:.4f}", flush=True)
            if epoca >= C.MLP_MIN_EPOCAS and sin_mejora >= C.MLP_PACIENCIA:
                break
    hist = pd.DataFrame(historia)
    info = {"capas_ocultas": list(C.MLP_CAPAS), "epocas_entrenadas": int(len(hist)),
            "epoca_optima": int(mejor_epoca), "val_loss_optima": float(mejor_loss),
            "min_epocas": C.MLP_MIN_EPOCAS, "paciencia": C.MLP_PACIENCIA,
            "epoca_inicio_sobreajuste": detectar_divergencia(hist)}
    return mejor, hist, info


def detectar_divergencia(hist: pd.DataFrame):
    """Primera época, posterior al mínimo de val_loss, en la que val_loss sube mientras train_loss baja.

    Como el entrenamiento se detiene tras `paciencia` épocas sin mejora, a partir de esa época
    val_loss ya no vuelve a su mínimo: la divergencia es sostenida.
    """
    v, t = hist["val_loss"].to_numpy(), hist["train_loss"].to_numpy()
    i_min = int(np.argmin(v))
    for i in range(i_min + 1, len(hist)):
        if v[i] > v[i - 1] and t[i] < t[i - 1]:
            return int(hist["epoca"].iloc[i])
    return None


# ----------------------------------------------------------------------------- evaluación
def evaluar_binario(y, p, umbral=0.5):
    pred = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "f1": f1_score(y, pred), "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1),
            "fpr": fp / (fp + tn), "accuracy": accuracy_score(y, pred), "log_loss": log_loss(y, p)}


def evaluar_multiclase(y, proba, nombres_clases):
    pred = proba.argmax(1)
    rep = classification_report(y, pred, target_names=nombres_clases, output_dict=True, zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "f1_ponderado": f1_score(y, pred, average="weighted"), "log_loss": log_loss(y, proba),
            "por_clase": {k: rep[k] for k in nombres_clases},
            "matriz_confusion": confusion_matrix(y, pred).tolist()}


# ----------------------------------------------------------------------------- gráficas
def grafica_convergencia(curva_lr, curva_xgb, hist_mlp, info_xgb, info_mlp, titulo_caso):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(curva_lr["iteraciones"], curva_lr["train_loss"], "o-", color=PALETA[0], label="Entrenamiento")
    ax[0].plot(curva_lr["iteraciones"], curva_lr["val_loss"], "s--", color=PALETA[1], label="Validación")
    ax[0].set(title="Regresión logística", xlabel="Iteraciones máximas (lbfgs)", ylabel="Log-loss")
    ax[1].plot(curva_xgb["arboles"], curva_xgb["train_loss"], color=PALETA[0], label="Entrenamiento")
    ax[1].plot(curva_xgb["arboles"], curva_xgb["val_loss"], color=PALETA[1], label="Validación")
    ax[1].axvline(info_xgb["mejor_iteracion"], color="gray", ls=":", label=f"Óptimo = {info_xgb['mejor_iteracion']} árboles")
    ax[1].set(title="XGBoost (lr = 0.05, techo 1,000)", xlabel="Número de árboles", ylabel="Log-loss")
    ax[2].plot(hist_mlp["epoca"], hist_mlp["train_loss"], color=PALETA[0], label="train_loss")
    ax[2].plot(hist_mlp["epoca"], hist_mlp["val_loss"], color=PALETA[1], label="val_loss")
    ax[2].axvline(info_mlp["epoca_optima"], color="gray", ls=":", label=f"Época óptima = {info_mlp['epoca_optima']}")
    ax[2].axvline(C.MLP_MIN_EPOCAS, color=PALETA[2], ls="--", lw=0.8, label="Mínimo 50 épocas")
    ax[2].set(title="Red neuronal (backpropagation)", xlabel="Época", ylabel="Log-loss")
    for a in ax:
        a.legend(fontsize=7)
    fig.suptitle(titulo_caso, fontsize=10, fontweight="bold")
    return fig


def grafica_matrices_confusion(matrices: dict, etiquetas, titulo):
    fig, axs = plt.subplots(1, len(matrices), figsize=(4.2 * len(matrices), 3.6))
    for a, (nombre, m) in zip(np.atleast_1d(axs), matrices.items()):
        m = np.asarray(m)
        mn = m / m.sum(1, keepdims=True)
        a.imshow(mn, cmap="Blues", vmin=0, vmax=1)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                a.text(j, i, f"{m[i, j]:,}\n({mn[i, j]:.1%})", ha="center", va="center",
                       fontsize=7, color="white" if mn[i, j] > 0.6 else "black")
        a.set_xticks(range(len(etiquetas)), etiquetas, fontsize=7)
        a.set_yticks(range(len(etiquetas)), etiquetas, fontsize=7)
        a.set(title=nombre, xlabel="Predicción", ylabel="Real")
        a.grid(False)
    fig.suptitle(titulo, fontsize=10, fontweight="bold")
    return fig
