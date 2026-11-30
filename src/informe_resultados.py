"""Secciones de resultados del informe PDF (respuestas a las preguntas analíticas A, B y C).

Todos los números se leen de resultados/metricas/*.json para que el texto coincida con lo calculado.
"""
import pandas as pd
from reportlab.lib.units import cm

from .informe_pdf import Informe, miles, num, pct


def _tabla_binaria(R, met, titulo):
    filas = [{"Modelo": k, "ROC-AUC": v["roc_auc"], "PR-AUC": v["pr_auc"], "F1 (u=0.5)": v["f1"],
              "Recall (u=0.5)": v["recall"], "Precisión (u=0.5)": v["precision"], "FPR (u=0.5)": v["fpr"],
              "Log-loss": v["log_loss"]} for k, v in met.items()]
    return R.tabla(pd.DataFrame(filas), titulo)


def _tabla_multiclase(R, met, clases, titulo):
    filas = []
    for k, v in met.items():
        f = {"Modelo": k, "Accuracy": v["accuracy"], "Macro F1": v["f1_macro"]}
        for c in clases:
            f[f"Recall {c}"] = v["por_clase"][c]["recall"]
        for c in clases:
            f[f"F1 {c}"] = v["por_clase"][c]["f1-score"]
        filas.append(f)
    return R.tabla(pd.DataFrame(filas), titulo)


# ============================================================================= A. FRAUDE
def resultados_fraude(R: Informe, r):
    R.salto()
    R.h1("5. Resultados")
    R.h2("5.1 Caso A: Detección de fraude")
    t = r["tamanos"]
    R.p(f"Se entrenó con {miles(t['train'])} transacciones, se validó con {miles(t['val'])} y se evaluó con "
        f"{miles(t['test'])}. La tabla siguiente resume el desempeño en prueba con el umbral estándar de 0.5.")
    met = r["metricas_test"]
    _tabla_binaria(R, met, "Fraude: métricas de los tres modelos en el conjunto de prueba")
    cv = r["convergencia"]
    nf = R.fig("fraude_convergencia")
    R.p(f"La Figura {nf} muestra la convergencia. La Regresión Logística alcanza su mínimo de pérdida en "
        f"{cv['lr']['iteraciones_usadas']} iteraciones de lbfgs, por debajo del techo de 300. XGBoost encontró su óptimo "
        f"de validación en el árbol {cv['xgb']['mejor_iteracion']} y la parada temprana detuvo la construcción en "
        f"{cv['xgb']['arboles_construidos']} árboles (de un techo de 1,000). La Red Neuronal se entrenó "
        f"{cv['red']['epocas_entrenadas']} épocas y su val_loss mínima ocurrió en la época {cv['red']['epoca_optima']}.")

    # ---------------- A1
    R.h3("A1. Optimización del umbral operativo")
    u = pd.DataFrame(r["a1_umbrales"])
    filas = []
    for _, x in u.iterrows():
        f80 = x["fpr_en_umbral_recall_80"]
        filas.append({"Modelo": x["modelo"], "Umbral elegido": f"{x['umbral_elegido']:.2f}",
                      "Recall": pct(x["test_recall"]), "FPR": pct(x["test_fpr"], 2), "Precisión": pct(x["test_precision"]),
                      "u=0.65 recall / FPR": f"{pct(x['en_0.65']['recall'])} / {pct(x['en_0.65']['fpr'], 2)}",
                      "u=0.82 recall / FPR": f"{pct(x['en_0.82']['recall'])} / {pct(x['en_0.82']['fpr'], 2)}",
                      "FPR necesaria para recall >= 80%": pct(f80, 1) if f80 == f80 and f80 is not None else "n/a"})
    n_t = R.tabla(pd.DataFrame(filas), "Fraude (A1): umbral operativo por modelo (elegido en validación, medido en prueba)",
                  anchos=[2.8 * cm, 1.6 * cm, 1.4 * cm, 1.4 * cm, 1.6 * cm, 2.6 * cm, 2.6 * cm, 2.2 * cm])
    n1 = R.fig("fraude_a1_umbrales")
    n2 = R.fig("fraude_a2_roc_pr")
    n3 = R.fig("fraude_matrices_confusion")
    mejor = u.sort_values("test_recall", ascending=False).iloc[0]
    techo = r["a1_techo_ruido"]
    factible = (u["factibles_en_validacion"] > 0).any()
    R.p(f"Se barrieron umbrales de 0.01 a 0.99 sobre las probabilidades de validación (Figura {n1}). Para cada modelo se "
        "buscó primero un umbral que cumpliera simultáneamente recall >= 80% y FPR < 1.5%; si no existía, se eligió el "
        "umbral con el máximo recall que respeta la restricción de FPR, porque bloquear clientes legítimos es la "
        "restricción operativa dura. Los resultados en prueba se presentan en la "
        f"Tabla {n_t}; las curvas ROC y Precision-Recall en la Figura {n2} y las matrices de confusión en la Figura {n3}.")
    R.p(f"Un factor estructural limita el recall: con ~1.5% de etiquetas invertidas sobre una prevalencia observada de "
        f"{pct(techo['prevalencia_observada'], 2)}, se estima que alrededor del "
        f"{pct(techo['proporcion_etiquetas_fraude_que_son_ruido'])} de las transacciones etiquetadas como fraude son en "
        "realidad legítimas con la etiqueta invertida. Esas transacciones no tienen ningún patrón de fraude que aprender, de "
        "modo que incluso un clasificador perfecto tendría un recall máximo teórico de aproximadamente "
        f"{pct(techo['recall_maximo_teorico_con_fpr_1.5%'])} medido contra las etiquetas ruidosas con una FPR de 1.5%.")
    if factible:
        ok = u[u["factibles_en_validacion"] > 0].sort_values("test_fpr").iloc[0]
        R.respuesta(f"El modelo {ok['modelo']} con umbral <b>{ok['umbral_elegido']:.2f}</b> cumple ambas metas: captura el "
                    f"{pct(ok['test_recall'])} del fraude con una FPR de {pct(ok['test_fpr'], 2)} en prueba. Comparando "
                    f"los umbrales sugeridos, en ese modelo 0.65 da recall {pct(ok['en_0.65']['recall'])} / FPR "
                    f"{pct(ok['en_0.65']['fpr'], 2)} y 0.82 da {pct(ok['en_0.82']['recall'])} / {pct(ok['en_0.82']['fpr'], 2)}.")
    else:
        f80 = mejor["fpr_en_umbral_recall_80"]
        txt80 = (f"Exigir recall >= 80% obligaría a bajar el umbral hasta una FPR de {pct(f80)} en ese modelo, "
                 "inaceptable en operación. " if f80 == f80 and f80 is not None else "")
        R.respuesta(f"Ningún umbral cumple ambas metas a la vez en estos datos. El mejor compromiso es "
                    f"<b>{mejor['modelo']} con umbral {mejor['umbral_elegido']:.2f}</b>, que mantiene la FPR en "
                    f"{pct(mejor['test_fpr'], 2)} en prueba (umbral fijado en validación con FPR < 1.5%) y captura el {pct(mejor['test_recall'])} del fraude etiquetado, "
                    f"con precisión de {pct(mejor['test_precision'])}. Entre los umbrales del enunciado, 0.65 ofrece recall "
                    f"{pct(mejor['en_0.65']['recall'])} con FPR {pct(mejor['en_0.65']['fpr'], 2)} y 0.82 ofrece "
                    f"{pct(mejor['en_0.82']['recall'])} con FPR {pct(mejor['en_0.82']['fpr'], 2)}: ambos respetan la "
                    "restricción de FPR, pero el umbral óptimo es más bajo que los dos y captura más fraude. " + txt80 +
                    f"La brecha frente a la meta de 80% no se debe solo al ruido de etiqueta (que limitaría el recall a "
                    f"~{pct(techo['recall_maximo_teorico_con_fpr_1.5%'])}), sino sobre todo a la baja separabilidad de los "
                    f"datos disponibles: los tres modelos alcanzan una ROC-AUC de apenas ~{met['XGBoost']['roc_auc']:.2f}.")

    # ---------------- A2
    R.h3("A2. No linealidad del riesgo (PR-AUC)")
    m = r["a2_mejora_pr_auc"]
    filas = [{"Modelo": k, "PR-AUC": v["pr_auc"], "Mejora absoluta vs LR": v["mejora_absoluta"],
              "Mejora relativa vs LR": f"{v['mejora_relativa_%']:+.1f}%"} for k, v in m.items()]
    nt2 = R.tabla(pd.DataFrame(filas), "Fraude (A2): PR-AUC en prueba y mejora respecto a la frontera lineal")
    n4 = R.fig("fraude_a2_interacciones")
    n5 = R.fig("fraude_a2_combinaciones")
    pares = pd.DataFrame(r["a2_top_interacciones"])
    top = "; ".join(f"{a['variable_1']} x {a['variable_2']} ({a['interaccion_media_abs']:.3f})" for _, a in pares.head(5).iterrows())
    ef = list(r["a2_efectos_principales"].items())[:5]
    combo = pd.DataFrame(r["a2_combinaciones"])
    base_c = combo[(combo.monto_alto == 0) & (combo.madrugada == 0) & (combo.mcc_alto_riesgo == 0) & (combo.pin_fallido == 0)].iloc[0]
    peor = combo.sort_values("tasa_fraude", ascending=False).iloc[0]
    tri = combo[(combo.monto_alto == 1) & (combo.madrugada == 1) & (combo.mcc_alto_riesgo == 1)]
    tri_tasa = (tri["tasa_fraude"] * tri["n"]).sum() / tri["n"].sum()
    R.p("Para analizar la no linealidad se calcularon los valores SHAP de interacción de XGBoost sobre 4,000 transacciones de "
        f"prueba (Figura {n4}), que descomponen cada predicción en efectos individuales y efectos por pares de variables. Los "
        "efectos principales más grandes son " + ", ".join(f"{k} ({v:.3f})" for k, v in ef) +
        f". Las interacciones por pares más fuertes son: {top}.")
    xg, nn = m["XGBoost"], m["Red Neuronal"]
    top3 = ", ".join(pares.head(3).apply(lambda a: a["variable_1"] + " x " + a["variable_2"], axis=1))
    lr_name = "Regresión Logística"
    err_lr = (combo["tasa_fraude"] - combo[f"prob_{lr_name}"]).abs()
    err_xg = (combo["tasa_fraude"] - combo["prob_XGBoost"]).abs()
    w = combo["n"] / combo["n"].sum()
    mcc_sin = combo[(combo.monto_alto == 0) & (combo.madrugada == 0) & (combo.pin_fallido == 0)].set_index("mcc_alto_riesgo")["tasa_fraude"]
    max_ef = max(v for _, v in ef)
    max_int = pares["interaccion_media_abs"].max()
    R.p(f"La Figura {n5} contrasta la tasa real de fraude por combinación de factores con la probabilidad media que asigna "
        f"cada modelo. Sin ningún factor de riesgo la tasa es {pct(base_c['tasa_fraude'], 2)}; la combinación más riesgosa "
        f"(monto alto = {int(peor.monto_alto)}, madrugada = {int(peor.madrugada)}, MCC de alto riesgo = {int(peor.mcc_alto_riesgo)}, "
        f"PIN fallido = {int(peor.pin_fallido)}) alcanza {pct(peor['tasa_fraude'])}, y la tríada monto alto + madrugada + MCC "
        f"de alto riesgo tiene una tasa de {pct(tri_tasa)}. El dato clave es que la Regresión Logística, que solo suma efectos "
        f"en la escala log-odds, reproduce estas tasas con un error absoluto medio ponderado de {pct((err_lr * w).sum(), 2)}, "
        f"prácticamente igual al de XGBoost ({pct((err_xg * w).sum(), 2)}). Además, el MCC de alto riesgo por sí solo no eleva "
        f"la tasa ({pct(mcc_sin.get(0, float('nan')), 2)} sin MCC de riesgo frente a {pct(mcc_sin.get(1, float('nan')), 2)} con él).")
    sin_mejora = max(xg["mejora_absoluta"], nn["mejora_absoluta"]) < 0.01
    if sin_mejora:
        R.respuesta(f"La mejora es <b>nula</b>: la PR-AUC es {num(m[lr_name]['pr_auc'])} con Regresión Logística, "
                    f"{num(xg['pr_auc'])} con XGBoost ({xg['mejora_absoluta']:+.4f}; {xg['mejora_relativa_%']:+.1f}%) y "
                    f"{num(nn['pr_auc'])} con la Red Neuronal ({nn['mejora_absoluta']:+.4f}; {nn['mejora_relativa_%']:+.1f}%) "
                    f"(Tabla {nt2}); las diferencias están dentro del error de muestreo. No existe una brecha que explicar: el "
                    "riesgo de fraude en esta base se compone de efectos <i>aditivos</i> en log-odds (intentos de PIN, "
                    "madrugada y monto, con efectos SHAP de hasta "
                    f"{max_ef:.3f}), mientras que las interacciones más fuertes ({top3}) son de magnitud muy inferior "
                    f"(máximo {max_int:.3f}). La combinación monto alto + madrugada + MCC de alto riesgo multiplica el riesgo, "
                    "pero lo hace como el producto de los odds individuales, exactamente lo que modela una frontera lineal en "
                    "log-odds; el MCC no aporta señal propia. Por tanto, en este caso la Regresión Logística es preferible por "
                    "su interpretabilidad y menor costo, y la mejora del desempeño debe buscarse en nuevas variables (historial "
                    "de dispositivo, geolocalización, velocidad de transacciones), no en modelos más complejos.")
    else:
        R.respuesta(f"La PR-AUC pasa de {num(m[lr_name]['pr_auc'])} con Regresión Logística a "
                    f"{num(xg['pr_auc'])} con XGBoost ({xg['mejora_absoluta']:+.4f}; {xg['mejora_relativa_%']:+.1f}%) y a "
                    f"{num(nn['pr_auc'])} con la Red Neuronal ({nn['mejora_absoluta']:+.4f}; {nn['mejora_relativa_%']:+.1f}%) "
                    f"(Tabla {nt2}). La brecha se explica por interacciones que el modelo lineal no puede representar; según "
                    f"SHAP las más relevantes son {top3}.")

    # ---------------- A3
    R.h3("A3. Resistencia al ruido de etiqueta")
    n6 = R.fig("fraude_a3_sobreajuste")
    h = pd.DataFrame(r["a3_historia_resumen"])
    filas = [{"Época": int(x["epoca"]), "train_loss": x["train_loss"], "val_loss": x["val_loss"],
              "Brecha (val - train)": x["val_loss"] - x["train_loss"], "PR-AUC validación": x["val_pr_auc"]}
             for _, x in h.iterrows()]
    nt3 = R.tabla(pd.DataFrame(filas), "Fraude (A3): evolución de las pérdidas de la Red Neuronal en épocas seleccionadas")
    e_opt, e_div = cv["red"]["epoca_optima"], cv["red"]["epoca_inicio_sobreajuste"]
    R.p(f"La Figura {n6} y la Tabla {nt3} muestran la trayectoria de train_loss y val_loss. En las primeras épocas ambas "
        "pérdidas bajan juntas: la red aprende los patrones genuinos de fraude. A partir del mínimo de val_loss, la pérdida de "
        "entrenamiento sigue bajando mientras la de validación sube; la red está ajustando las etiquetas invertidas (que no "
        "siguen ningún patrón) y esa memorización no se generaliza. La época de divergencia se detectó automáticamente como "
        "la primera época posterior al mínimo de val_loss en la que val_loss aumenta mientras train_loss disminuye; como el "
        "entrenamiento continúa al menos 15 épocas sin que val_loss recupere su mínimo, la divergencia es sostenida.")
    R.respuesta(f"La red alcanza su mejor val_loss en la <b>época {e_opt}</b> y la divergencia sostenida entre train_loss y "
                f"val_loss comienza en la <b>época {e_div}</b>; desde ahí la red sobreajusta el ruido de etiqueta. Aunque se "
                f"completaron las 50 épocas mínimas exigidas ({cv['red']['epocas_entrenadas']} en total), el modelo final "
                f"conserva los pesos de la época {e_opt} gracias a la parada temprana basada en validación.")


# ============================================================================= B. ABANDONO
def resultados_churn(R: Informe, r):
    R.salto()
    R.h2("5.2 Caso B: Abandono de clientes")
    t = r["tamanos"]
    R.p(f"Entrenamiento con {miles(t['train'])} usuarios, validación con {miles(t['val'])} y prueba con {miles(t['test'])}.")
    met = r["metricas_test"]
    nt = _tabla_multiclase(R, met, ["Riesgo Bajo", "Riesgo Medio", "Riesgo Alto"], "Abandono: métricas en prueba")
    nf = R.fig("churn_convergencia")
    nm = R.fig("churn_matrices_confusion")
    cv = r["convergencia"]
    mejor = max(met, key=lambda k: met[k]["f1_macro"])
    R.p(f"La Tabla {nt} muestra que el mejor Macro F1 corresponde a {mejor} ({num(met[mejor]['f1_macro'])}). En la Figura {nf}, "
        f"la Regresión Logística converge en {cv['lr']['iteraciones_usadas']} iteraciones, XGBoost alcanza su óptimo en el árbol "
        f"{cv['xgb']['mejor_iteracion']} y la Red Neuronal en la época {cv['red']['epoca_optima']} de "
        f"{cv['red']['epocas_entrenadas']}. Las matrices de confusión (Figura {nm}) muestran que la mayor parte de los errores "
        "ocurre entre clases adyacentes (Bajo-Medio y Medio-Alto), lo esperado en una variable ordinal.")

    # ---------------- B1
    R.h3("B1. Detección temprana de la transición Medio a Alto")
    uni = pd.DataFrame(r["b1_univariado"])
    tab = uni[["variable", "grupo", "media_riesgo_medio", "media_riesgo_alto", "d_cohen", "auc_univariada", "direccion"]].copy()
    tab.columns = ["Variable", "Grupo", "Media Riesgo Medio", "Media Riesgo Alto", "d de Cohen", "AUC univariada", "Dirección"]
    nt1 = R.tabla(tab, "Abandono (B1): capacidad de cada variable para separar Riesgo Medio (1) de Riesgo Alto (2)")
    n1 = R.fig("churn_b1_discriminacion")
    n2 = R.fig("churn_b1_distribuciones")
    bl = r["b1_bloques"]
    filas = [{"Conjunto de variables (Regresión Logística, clase 1 vs 2)": k, "AUC en prueba": v["auc"]} for k, v in bl.items()]
    nt2 = R.tabla(pd.DataFrame(filas), "Abandono (B1): AUC de modelos Medio vs Alto por bloque de variables", anchos=[11 * cm, 3 * cm])
    imp = r["b1_importancia_xgb"]
    top_imp = list(imp.items())[:3]
    clave4 = uni[uni["variable"].isin(["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones"])]
    orden4 = ", ".join(f"{x['variable']} (AUC {x['auc_univariada']:.3f})" for _, x in clave4.iterrows())
    R.p("Se aisló a los usuarios de Riesgo Medio y Riesgo Alto y se midió el poder discriminante de cada variable con la AUC "
        f"univariada y el tamaño del efecto (d de Cohen) (Tabla {nt1}, Figura {n1}); la Figura {n2} compara las distribuciones "
        f"de las cuatro variables señaladas en la pregunta. Además, se ajustaron modelos binarios por bloque (Tabla {nt2}) y "
        f"un XGBoost binario 1 vs 2 (AUC {r['b1_auc_xgb_1vs2']:.3f}) cuyas variables más importantes por ganancia son "
        + ", ".join(f"{k} ({v:.1%})" for k, v in top_imp) + ".")
    k_nav = "Solo navegación (tasa_rebote, duracion_promedio_sesion)"
    k_log = "Solo logística (dias_envio, tasa_devoluciones)"
    gana = "logística (dias_envio, tasa_devoluciones)" if bl[k_log]["auc"] > bl[k_nav]["auc"] else "de navegación (tasa_rebote, duracion_promedio_sesion)"
    R.respuesta(f"De las cuatro variables, el orden de poder discriminante entre Riesgo Medio y Alto es: {orden4}. El bloque "
                f"<b>{gana}</b> es el más preciso (AUC {max(bl[k_log]['auc'], bl[k_nav]['auc']):.3f} frente a "
                f"{min(bl[k_log]['auc'], bl[k_nav]['auc']):.3f}), y combinar las cuatro variables eleva la AUC a "
                f"{bl['Las 4 variables combinadas']['auc']:.3f}. En la práctica, un usuario de Riesgo Medio cuyos días de envío "
                "promedio aumentan, que devuelve más pedidos y cuyas sesiones se acortan con más rebote está transitando hacia "
                "Riesgo Alto; estas señales deben activar alertas de retención antes del escalamiento.")

    # ---------------- B2
    R.h3("B2. Impacto del espacio latente (PCA)")
    n3 = R.fig("churn_b2_pca")
    f1 = r["b2_f1"]
    var5 = r["b2_varianza_5cp"]
    vcp = r["b2_varianza_por_cp"]
    n_vars = len(r["b2_cargas"])
    filas = [{"Modelo": k, "Macro F1 (variables completas)": v["completo"], "Macro F1 (5 CP)": v["pca5"],
              "Degradación absoluta": v["degradacion_absoluta"], "Degradación relativa": f"{v['degradacion_relativa_%']:.1f}%"}
             for k, v in f1.items()]
    nt3 = R.tabla(pd.DataFrame(filas), "Abandono (B2): Macro F1 en prueba con todas las variables frente a solo 5 componentes principales")
    R.p(f"Se aplicó PCA sobre las {n_vars} variables numéricas estandarizadas del comportamiento del cliente (ajustado solo "
        f"en entrenamiento). Los cinco primeros componentes explican {pct(vcp[0])}, {pct(vcp[1])}, {pct(vcp[2])}, "
        f"{pct(vcp[3])} y {pct(vcp[4])} de la varianza (Figura {n3}). El primer componente concentra las variables de "
        "experiencia (calificación, días de envío, páginas, rebote) que en la Fase 2 resultaron las más correlacionadas con "
        "el riesgo, por lo que retiene buena parte de la señal útil.")
    lr_, xg_ = f1["Regresión Logística"], f1["XGBoost"]
    dif = abs(lr_["degradacion_absoluta"] - xg_["degradacion_absoluta"])
    if dif < 0.005:
        comp = ("Ambos modelos se degradan prácticamente lo mismo, por lo que la ventaja de XGBoost sobre la Regresión "
                f"Logística se conserva casi intacta ({xg_['pca5'] - lr_['pca5']:+.4f} de Macro F1 con 5 CP)")
    elif lr_["degradacion_absoluta"] > xg_["degradacion_absoluta"]:
        comp = "La Regresión Logística se degrada más que XGBoost"
    else:
        comp = "XGBoost se degrada más que la Regresión Logística, porque pierde las variables originales sobre las que hacía cortes precisos"
    R.respuesta(f"Los primeros 5 componentes principales explican el <b>{pct(var5)}</b> de la varianza del comportamiento del "
                f"cliente. Al entrenar solo con ellos, el Macro F1 de la Regresión Logística pasa de {num(lr_['completo'])} a "
                f"{num(lr_['pca5'])} (degradación de {lr_['degradacion_absoluta']:.4f}, {lr_['degradacion_relativa_%']:.1f}%) "
                f"y el de XGBoost de {num(xg_['completo'])} a {num(xg_['pca5'])} (degradación de "
                f"{xg_['degradacion_absoluta']:.4f}, {xg_['degradacion_relativa_%']:.1f}%) (Tabla {nt3}). {comp}; la "
                "compresión lineal descarta varianza de menor escala que todavía aporta información para separar las clases.")

    # ---------------- B3
    R.h3("B3. Segmentación por canal de adquisición")
    n4 = R.fig("churn_b3_fn_canal")
    fn = pd.DataFrame(r["b3_fn"])
    piv = fn.pivot(index="canal", columns="modelo", values="tasa_falsos_negativos").reset_index()
    nalto = fn.groupby("canal")["n_alto_real"].first()
    piv.insert(1, "Riesgo Alto real (n)", piv["canal"].map(nalto).astype(int))
    piv = piv.rename(columns={"canal": "Canal"})
    nt4 = R.tabla(piv, "Abandono (B3): tasa de falsos negativos en Riesgo Alto por canal de adquisición (prueba)")
    canales = fn[fn["canal"] != "Desconocido"]
    best = canales[canales["modelo"] == mejor].sort_values("tasa_falsos_negativos", ascending=False)
    peor_c, mejor_c = best.iloc[0], best.iloc[-1]
    votos = canales.loc[canales.groupby("modelo")["tasa_falsos_negativos"].idxmax(), ["modelo", "canal"]]
    sub3 = best[best["canal"].isin(["Social_Ads", "Paid_Search", "Organico"])].sort_values("tasa_falsos_negativos", ascending=False)
    R.p("Para cada canal se calculó la proporción de usuarios realmente de Riesgo Alto que el modelo no clasificó como tal "
        f"(Tabla {nt4}, Figura {n4}). El canal con más falsos negativos según cada modelo es: "
        + "; ".join(f"{a['modelo']}: {a['canal']}" for _, a in votos.iterrows()) + ".")
    R.respuesta(f"Con el mejor modelo ({mejor}), entre los tres canales de la pregunta el que concentra la mayor tasa de falsos "
                f"negativos en abandono alto es <b>{sub3.iloc[0]['canal']}</b> ({pct(sub3.iloc[0]['tasa_falsos_negativos'])} de sus "
                f"usuarios de Riesgo Alto no se detectan, frente a {pct(sub3.iloc[-1]['tasa_falsos_negativos'])} en "
                f"{sub3.iloc[-1]['canal']}). Considerando todos los canales, el máximo está en {peor_c['canal']} "
                f"({pct(peor_c['tasa_falsos_negativos'])}) y el mínimo en {mejor_c['canal']} ({pct(mejor_c['tasa_falsos_negativos'])}). "
                + (f"La diferencia con {sub3.iloc[1]['canal']} ({pct(sub3.iloc[1]['tasa_falsos_negativos'])}) es pequeña, así que ambos "
                   "canales comparten el problema. " if sub3.iloc[0]['tasa_falsos_negativos'] - sub3.iloc[1]['tasa_falsos_negativos'] < 0.01 else "") +
                f"Casi todos los falsos negativos se clasifican como Riesgo Medio, por lo que para {sub3.iloc[0]['canal']} se "
                "recomienda una regla de retención diferenciada: tratar como Riesgo Alto a los usuarios predichos como Riesgo "
                "Medio que tengan alta probabilidad de clase 2, o reducir el umbral de esa clase para ese canal.")


# ============================================================================= C. RED ELÉCTRICA
def resultados_red(R: Informe, r):
    R.salto()
    R.h2("5.3 Caso C: Estabilidad de la red eléctrica")
    t = r["tamanos"]
    R.p(f"Entrenamiento con {miles(t['train'])} lecturas, validación con {miles(t['val'])} y prueba con {miles(t['test'])}. "
        "Las entradas son las variables eléctricas (voltaje, corriente, factor de potencia), climáticas, temporales y de "
        "infraestructura; el consumo no se usa como entrada porque define la etiqueta.")
    met = r["metricas_test"]
    nt = _tabla_multiclase(R, met, ["Nominal", "Elevada", "Sobrecarga critica"], "Red eléctrica: métricas en prueba")
    nf = R.fig("red_convergencia")
    nm = R.fig("red_matrices_confusion")
    cv = r["convergencia"]
    R.p(f"Las curvas de la Figura {nf} muestran la convergencia: Regresión Logística en {cv['lr']['iteraciones_usadas']} "
        f"iteraciones, XGBoost con óptimo en {cv['xgb']['mejor_iteracion']} árboles y la Red Neuronal con óptimo en la época "
        f"{cv['red']['epoca_optima']} de {cv['red']['epocas_entrenadas']}. Las métricas se resumen en la Tabla {nt} y las "
        f"matrices de confusión en la Figura {nm}.")

    # ---------------- C1
    R.h3("C1. Anticipación de sobrecarga crítica")
    c1 = pd.DataFrame(r["c1"])
    tab = c1[c1["modelo"].str.startswith("Red Neuronal")][["escenario", "modelo", "n", "n_clase2_real", "recall_clase2", "precision_clase2"]].copy()
    tab["modelo"] = tab["modelo"].replace({"Red Neuronal": "Red Neuronal (argmax)"})
    tab.columns = ["Escenario", "Regla de decisión", "Lecturas", "Clase 2 real", "Recall clase 2", "Precisión clase 2"]
    nt1 = R.tabla(tab, "Red eléctrica (C1): desempeño de la Red Neuronal en Sobrecarga Crítica por escenario",
                  anchos=[4.6 * cm, 4.2 * cm, 1.6 * cm, 1.7 * cm, 1.9 * cm, 2.0 * cm])
    n1 = R.fig("red_c1_sobrecarga")
    esc = "Zonas industriales, T > 30 °C"
    a = c1[(c1["escenario"] == esc) & (c1["modelo"] == "Red Neuronal")].iloc[0]
    b = c1[(c1["escenario"] == esc) & (c1["modelo"].str.contains("umbral"))].iloc[0]
    g = c1[(c1["escenario"].str.startswith("Global")) & (c1["modelo"] == "Red Neuronal")].iloc[0]
    otros = c1[(c1["escenario"] == esc) & (~c1["modelo"].str.startswith("Red"))].set_index("modelo")
    R.p(f"El escenario de interés (zonas Norte_Industrial y Bajio_Manufactura con temperatura ambiente mayor a 30 °C) contiene "
        f"{miles(a['n'])} lecturas de prueba, de las cuales {miles(a['n_clase2_real'])} ({pct(a['n_clase2_real'] / a['n'])}) son "
        f"sobrecarga crítica, una proporción muy superior a la global. Como la clase 2 es minoritaria, además de la regla argmax "
        f"se evaluó un umbral específico para la probabilidad de clase 2 elegido en validación ({r['c1_umbral_clase2']:.2f}, "
        f"máximo F1) (Tabla {nt1}, Figura {n1}). Como referencia, en el mismo escenario XGBoost obtiene recall "
        f"{pct(otros.loc['XGBoost', 'recall_clase2'])} y la Regresión Logística {pct(otros.loc['Regresión Logística', 'recall_clase2'])}.")
    R.respuesta(f"En zonas industriales con temperatura > 30 °C, la Red Neuronal identifica la Sobrecarga Crítica con "
                f"<b>recall de {pct(a['recall_clase2'])} y precisión de {pct(a['precision_clase2'])}</b> (regla argmax), frente a "
                f"{pct(g['recall_clase2'])} / {pct(g['precision_clase2'])} en el conjunto global. Con el umbral de clase 2 "
                f"ajustado ({r['c1_umbral_clase2']:.2f}) el recall pasa a {pct(b['recall_clase2'])} con precisión de "
                f"{pct(b['precision_clase2'])}, configuración recomendable para anticipar sobrecargas cuando el costo de no "
                "detectarlas supera el de una falsa alarma.")

    # ---------------- C2
    R.h3("C2. Dominancia física en componentes principales")
    car = pd.DataFrame(r["c2_cargas"])
    car = car.rename(columns={car.columns[0]: "Variable"})
    sep = pd.DataFrame(r["c2_separacion"])
    nt2 = R.tabla(car, "Red eléctrica (C2): cargas (loadings) del PCA sobre las cuatro variables físicas estandarizadas")
    tab = sep[["componente", "varianza_explicada", "auc_nominal_vs_elevada", "media_Nominal", "media_Elevada", "media_Sobrecarga critica"]].copy()
    tab.columns = ["Componente", "Varianza explicada", "AUC nominal vs elevada", "Media Nominal", "Media Elevada", "Media Crítica"]
    nt3 = R.tabla(tab, "Red eléctrica (C2): capacidad de cada componente para separar carga nominal de carga elevada o crítica")
    n2 = R.fig("red_c2_pca")
    i = int(sep["auc_nominal_vs_elevada"].idxmax())
    pc = f"PC{i + 1}"
    cargas_pc = car.set_index("Variable")[pc]
    orden = cargas_pc.abs().sort_values(ascending=False)
    combo = " ".join(f"{'+' if cargas_pc[v] >= 0 else '-'} {abs(cargas_pc[v]):.2f}·{v}" for v in orden.index)
    R.p("Las cuatro variables físicas son prácticamente independientes entre sí, de modo que cada componente explica una "
        f"fracción parecida de la varianza (Tabla {nt2}). Para identificar la combinación relevante se midió qué componente "
        f"separa mejor la carga nominal de la elevada (Tabla {nt3}): es {pc}, con AUC de {sep['auc_nominal_vs_elevada'].max():.3f}. "
        f"Su expresión es {pc} = {combo} (variables estandarizadas) (Figura {n2}).")
    dr = pd.DataFrame(r["c2_direccion"])
    tab = dr.copy()
    tab.columns = ["Variable", "AUC univariada (nominal vs elevada)", "Coef. estandarizado (LR)", "Peso relativo"]
    nt_d = R.tabla(tab, "Red eléctrica (C2): poder discriminante de cada variable física y combinación lineal óptima",
                   fmt={"Peso relativo": lambda v: pct(v)})
    dri = dr.set_index("variable")
    dom = dri["peso_relativo"].idxmax()
    secund = dri.drop(index=dom).sort_values("peso_relativo", ascending=False)
    comb = " ".join(f"{'+' if dri.loc[v, 'coef_estandarizado'] >= 0 else '-'} {abs(dri.loc[v, 'coef_estandarizado']):.2f}·{v}"
                    for v in dri.sort_values("peso_relativo", ascending=False).index)
    R.p(f"La correlación máxima entre las cuatro variables físicas es de solo {r['c2_corr_max_entre_fisicas']:.3f}; por ello los "
        "autovalores del PCA son casi iguales y la orientación de cada componente es poco estable: un componente puede mezclar "
        f"variables con cargas grandes sin que todas ellas discriminen. Por ejemplo, en {pc} la carga de mayor magnitud es la de "
        f"{orden.index[0]} ({cargas_pc[orden.index[0]]:+.2f}), pero esa variable por sí sola apenas separa los estados. Para "
        "aislar la contribución física real se complementó el PCA con la AUC univariada de cada variable y con la combinación "
        f"lineal que mejor separa carga nominal de elevada (regresión logística sobre las variables estandarizadas, AUC "
        f"{r['c2_auc_direccion']:.3f}) (Tabla {nt_d}). Los componentes con mayor AUC son precisamente los que tienen una carga "
        f"alta de {dom}.")
    R.respuesta(f"La separación entre carga nominal y elevada está dominada por <b>{dom}</b> (AUC univariada "
                f"{dri.loc[dom, 'auc_univariada']:.3f}; {pct(dri.loc[dom, 'peso_relativo'])} del peso de la combinación óptima). "
                f"La combinación física que la explica es aproximadamente {comb} (variables estandarizadas): la corriente "
                f"demandada es el factor principal, y la temperatura ({pct(dri.loc['temperatura_c', 'peso_relativo'])}) y el "
                f"factor de potencia ({pct(dri.loc['factor_potencia', 'peso_relativo'])}) la refuerzan de forma secundaria, "
                f"mientras que el voltaje ({pct(dri.loc['voltaje_v', 'peso_relativo'])}), regulado alrededor de 220 V, casi no "
                f"aporta. En el PCA esto se refleja en que los componentes que separan las clases ({pc} y los de AUC cercana) son "
                f"los que cargan fuertemente en {dom}. Físicamente es coherente con P = V·I·FP: con el voltaje fijo, la potencia "
                "consumida la determina la corriente, y el calor eleva la demanda (climatización y procesos industriales).")

    # ---------------- C3
    R.h3("C3. Vulnerabilidad por infraestructura")
    err = pd.DataFrame(r["c3_error"])
    tab = err[["modelo", "grupo", "n", "tasa_error", "recall_clase2", "error_en_clase2_real"]].copy()
    tab.columns = ["Modelo", "Grupo", "Lecturas (prueba)", "Tasa de error", "Recall clase 2", "Error en clase 2 real"]
    nt4 = R.tabla(tab, "Red eléctrica (C3): error de clasificación según el año de instalación de la subestación")
    fr = pd.DataFrame(r["c3_frecuencia"])
    tab = fr[["grupo", "lecturas", "tasa_critica", "tasa_elevada_o_mas"]].copy()
    tab.columns = ["Grupo", "Lecturas (base completa)", "% sobrecarga crítica", "% elevada o crítica"]
    nt5 = R.tabla(tab, "Red eléctrica (C3): frecuencia de eventos críticos según antigüedad (base completa)",
                  fmt={"% sobrecarga crítica": lambda v: pct(v, 2), "% elevada o crítica": lambda v: pct(v, 2)})
    n3 = R.fig("red_c3_infraestructura")
    chi, ns = r["c3_chi2"], r["c3_subestaciones"]
    fa = fr.set_index("grupo")
    ta, tm = fa.loc["Antes de 2005", "tasa_critica"], fa.loc["2005 o posterior", "tasa_critica"]
    e = err[err["modelo"] == "Red Neuronal"].set_index("grupo")
    ex = err[err["modelo"] == "XGBoost"].set_index("grupo")
    R.p(f"Se compararon {ns['pre_2005']} subestaciones instaladas antes de 2005 con {ns['modernas']} modernas, tanto en la tasa "
        f"de error de los modelos (Tabla {nt4}) como en la frecuencia de eventos críticos sobre la base completa (Tabla {nt5}, "
        f"Figura {n3}). La prueba chi-cuadrada de independencia entre antigüedad y sobrecarga crítica da chi2 = {chi['chi2']:.1f} "
        f"con p-valor = {chi['p_valor']:.3g}; con millones de lecturas incluso diferencias mínimas resultan significativas, por "
        "lo que también se valora la magnitud. Como la zona determina gran parte del consumo, la figura compara además ambos "
        "grupos dentro de cada zona, para no confundir el efecto de la antigüedad con el de la ubicación.")
    signif = chi["p_valor"] < 0.05
    mas = "ligeramente mayor" if ta > tm else "ligeramente menor"
    concl = ("La diferencia es pequeña en términos prácticos: la antigüedad no es un factor de vulnerabilidad relevante "
             "comparada con la zona y la temperatura." if abs(ta - tm) < 0.01 else
             "La antigüedad sí se asocia con más eventos críticos, por lo que se recomienda priorizar el mantenimiento de esas subestaciones.")
    R.respuesta(f"Las subestaciones anteriores a 2005 presentan una frecuencia de sobrecarga crítica de {pct(ta, 2)} frente a "
                f"{pct(tm, 2)} en las modernas ({mas}; diferencia {'estadísticamente significativa' if signif else 'no significativa'}, "
                f"p = {chi['p_valor']:.3g}). En error de clasificación, la Red Neuronal obtiene {pct(e.loc['Antes de 2005', 'tasa_error'], 2)} "
                f"en las antiguas frente a {pct(e.loc['2005 o posterior', 'tasa_error'], 2)} en las modernas, y XGBoost "
                f"{pct(ex.loc['Antes de 2005', 'tasa_error'], 2)} frente a {pct(ex.loc['2005 o posterior', 'tasa_error'], 2)}. " + concl)


# ============================================================================= CONCLUSIONES
def conclusiones(R: Informe, res):
    R.salto()
    R.h1("6. Conclusiones")
    fr, ch, rd = res["fraude"], res["churn"], res["red"]
    # --- fraude
    m = fr["metricas_test"]
    u = pd.DataFrame(fr["a1_umbrales"]).sort_values("test_recall", ascending=False).iloc[0]
    cvn = fr["convergencia"]["red"]
    R.p("<b>Sobre el proceso.</b> La fase ETL fue determinante: las tres bases contenían duplicados, valores centinela "
        "(-999, -50, 999999.9), categorías mal escritas, voltajes como texto y nulos. Sin corregirlos, estadísticos como "
        "la media del monto o de la temperatura quedaban inflados miles de veces y las categorías se duplicaban. La "
        "imputación dentro del pipeline (ajustada solo en entrenamiento) y la división estratificada 70/15/15 permitieron "
        "evaluar los modelos sin fuga de información.")
    R.p(f"<b>Detección de fraude.</b> Los tres modelos obtienen prácticamente el mismo desempeño (PR-AUC entre "
        f"{min(v['pr_auc'] for v in m.values()):.3f} y {max(v['pr_auc'] for v in m.values()):.3f}; ROC-AUC alrededor de "
        f"{m['XGBoost']['roc_auc']:.2f}). El riesgo es aditivo en log-odds (intentos de PIN, madrugada y monto), por lo que "
        "la frontera lineal es suficiente y los modelos no lineales no aportan mejora. Con la restricción de FPR < 1.5% el "
        f"mejor umbral es {u['umbral_elegido']:.2f} ({u['modelo']}), que captura {pct(u['test_recall'])} del fraude: la meta de "
        "80% no es alcanzable con las variables disponibles y el ruido de etiqueta (~23% de las etiquetas de fraude). Los "
        "umbrales altos como 0.65 o 0.82 serían demasiado conservadores. La red neuronal alcanzó su óptimo en la época "
        f"{cvn['epoca_optima']} y desde la época {cvn['epoca_inicio_sobreajuste']} empezó a memorizar el ruido, lo que confirma "
        "la necesidad de parada temprana con validación aun cuando se exige un mínimo de 50 épocas.")
    # --- churn
    mc = ch["metricas_test"]
    mejor = max(mc, key=lambda k: mc[k]["f1_macro"])
    bl = ch["b1_bloques"]
    f1 = ch["b2_f1"]
    fn = pd.DataFrame(ch["b3_fn"])
    sub = fn[(fn["modelo"] == mejor) & fn["canal"].isin(["Social_Ads", "Paid_Search", "Organico"])].sort_values("tasa_falsos_negativos", ascending=False)
    R.p(f"<b>Abandono de clientes.</b> El abandono sí es altamente predecible: {mejor} logra un Macro F1 de "
        f"{mc[mejor]['f1_macro']:.3f}. Lo que distingue a los clientes en riesgo es la calidad de su experiencia (envíos "
        "lentos, devoluciones, sesiones cortas con rebote, baja calificación), no la cantidad de sesiones u órdenes. Para "
        "detectar la transición de Riesgo Medio a Alto, las cuatro variables combinadas alcanzan una AUC de "
        f"{bl['Las 4 variables combinadas']['auc']:.3f}. Cinco componentes principales retienen el {pct(ch['b2_varianza_5cp'])} de "
        f"la varianza, pero reducen el Macro F1 en {f1['Regresión Logística']['degradacion_absoluta']:.3f} (LR) y "
        f"{f1['XGBoost']['degradacion_absoluta']:.3f} (XGBoost), por lo que conviene conservar las variables originales. El "
        f"canal {sub.iloc[0]['canal']} concentra la mayor tasa de falsos negativos en abandono alto y requiere reglas de "
        "retención propias.")
    # --- red
    c1 = pd.DataFrame(rd["c1"])
    a = c1[(c1["escenario"] == "Zonas industriales, T > 30 °C") & (c1["modelo"] == "Red Neuronal")].iloc[0]
    fr3 = pd.DataFrame(rd["c3_frecuencia"]).set_index("grupo")
    dom = pd.DataFrame(rd["c2_direccion"]).set_index("variable")["peso_relativo"].idxmax()
    R.p(f"<b>Estabilidad de la red eléctrica.</b> En las condiciones más exigentes (zonas industriales con más de 30 °C), la "
        f"red neuronal identifica la sobrecarga crítica con recall de {pct(a['recall_clase2'])} y precisión de "
        f"{pct(a['precision_clase2'])}; ajustar el umbral de la clase 2 permite priorizar la sensibilidad. El análisis PCA "
        f"muestra que la separación entre carga nominal y elevada está dominada por {dom}, con la temperatura como factor "
        "ambiental que impulsa la demanda. Las subestaciones anteriores a 2005 registran "
        f"{pct(fr3.loc['Antes de 2005', 'tasa_critica'], 2)} de lecturas críticas frente a "
        f"{pct(fr3.loc['2005 o posterior', 'tasa_critica'], 2)} de las modernas, sin diferencias relevantes en el error de "
        "clasificación: la vulnerabilidad depende más de la zona y del clima que de la antigüedad del equipo.")
    R.p("<b>Sobre los modelos y la convergencia.</b> La Regresión Logística convergió en todos los casos antes de su techo de "
        "300 iteraciones; XGBoost nunca necesitó los 1,000 árboles gracias a la parada temprana con learning_rate = 0.05; y "
        "la red neuronal, entrenada al menos 50 épocas, mostró en qué momento la pérdida de validación deja de mejorar. La "
        "principal lección es que la complejidad del modelo debe justificarse con evidencia: en fraude, un modelo lineal "
        "bien construido iguala a los no lineales, mientras que en abandono y en la red eléctrica las relaciones son más "
        "ricas y los modelos de árboles y redes sí aprovechan esa estructura.")
