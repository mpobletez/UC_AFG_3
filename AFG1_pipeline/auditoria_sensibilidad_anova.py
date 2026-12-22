#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auditoría auxiliar de sensibilidad de ANOVA en TRAIN.

Compara la referencia global de main (alpha=0.04 + humedad por criterio experto)
con otros alpha y con todas las candidatas válidas sin ANOVA. Además repite la
selección dentro de cada fold para distinguir sensibilidad descriptiva de una
evaluación temporal sin acceso a etiquetas futuras. No evalúa TEST ni modifica
el modelo oficial. Usa los mismos folds, preprocesador y métricas que main.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

if __package__:
    from .pipeline_afg1 import crear_pipeline, generar_folds, medir, separar_por_porcentaje_temporal
else:
    from pipeline_afg1 import crear_pipeline, generar_folds, medir, separar_por_porcentaje_temporal

UMBRALES_ALPHA = [0.0005, 0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
VARIABLE_EXPERTA = "E10000006_Humedad_relativa_media"


def leer_config(ruta: str | Path) -> dict:
    ruta_p = Path(ruta).resolve()
    cfg = json.loads(ruta_p.read_text(encoding="utf-8"))
    cfg["_base"] = str(ruta_p.parent)
    return cfg


def resolver(cfg: dict, ruta: str | Path) -> Path:
    r = Path(ruta)
    return r if r.is_absolute() else Path(cfg["_base"]) / r


def cargar_y_separar_train(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Mismo corte cronológico de main; la limpieza y el target se tratan solo en TRAIN."""
    ruta_excel = resolver(cfg, cfg["datos_excel"])
    df = pd.read_excel(ruta_excel, sheet_name=cfg["hoja_excel"], engine="openpyxl")
    df.columns = df.columns.astype(str).str.strip()
    df["año"] = pd.to_numeric(df["año"], errors="coerce")
    df["mes"] = pd.to_numeric(df["mes"], errors="coerce")
    if df[["año", "mes", "comuna"]].isna().any().any():
        raise ValueError("Llave temporal/comuna incompleta")
    df["fecha"] = pd.to_datetime(dict(year=df["año"].astype(int), month=df["mes"].astype(int), day=1))
    df = df.sort_values(["comuna", "fecha"]).reset_index(drop=True)
    if df.duplicated(["comuna", "fecha"]).any():
        raise ValueError("Panel con llaves comuna–mes duplicadas")
    n_total = len(df)
    train, test, particion = separar_por_porcentaje_temporal(df, cfg)
    del df, test
    obj = cfg["objetivo"]
    target_map = {"TRUE": 1, "FALSE": 0, True: 1, False: 0, "1": 1, "0": 0, 1: 1, 0: 0}
    s_obj = train[obj].map(target_map).fillna(train[obj])
    y = pd.to_numeric(s_obj, errors="coerce")
    if not y.isin([0, 1]).all():
        raise ValueError("Target no binario o faltante en TRAIN")
    train[obj] = y.astype(int)
    return train.reset_index(drop=True), {
        "n_total": n_total, "n_train": len(train),
        "positivos_train": int(train[obj].sum()), **particion
    }


def ejecutar_auditoria_anova_train(train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Ejecuta Etapas 3 y 4 (SimpleImputer mediana + RobustScaler + ANOVA f_classif) en TRAIN."""
    obj = cfg["objetivo"]
    train_aud = train.copy()
    cols_excluir = {"año", "mes", "fecha", "comuna", obj}
    protegidas = set(cfg["variables_climaticas"])
    # Se excluyen columnas vacías/constantes en el ámbito de ajuste, salvo
    # las climáticas protegidas; no se inspeccionan filas futuras.

    cols_num = []
    for col in train_aud.columns:
        if col in cols_excluir:
            continue
        serie = train_aud[col]
        if col not in protegidas and serie.nunique(dropna=True) <= 1:
            continue
        if pd.api.types.is_bool_dtype(serie):
            train_aud[col] = serie.astype(float)
            cols_num.append(col)
        elif pd.api.types.is_numeric_dtype(serie):
            cols_num.append(col)
        else:
            sl = serie.dropna().astype(str).str.strip()
            sl = sl[sl != ""]
            if len(sl) == 0:
                continue
            if pd.to_numeric(sl.str.replace(",", ".", regex=False), errors="coerce").notna().all():
                train_aud[col] = pd.to_numeric(
                    serie.astype(str).str.strip().str.replace(",", ".", regex=False),
                    errors="coerce",
                )
                cols_num.append(col)

    if not cols_num:
        raise ValueError("Sin variables numéricas en el ámbito de ajuste")
    X_raw = train_aud[cols_num].astype(float).replace([np.inf, -np.inf], np.nan)
    X_imp = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X_raw)
    X_esc = RobustScaler().fit_transform(X_imp)
    df_esc = pd.DataFrame(X_esc, columns=cols_num, index=train_aud.index)

    const_train = set(df_esc.columns[df_esc.nunique() <= 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f_scores, p_values = f_classif(df_esc.to_numpy(), train[obj].to_numpy())

    filas = []
    for col, fv, pv in zip(df_esc.columns, f_scores, p_values):
        es_const = (col in const_train) or pd.isna(fv) or pd.isna(pv)
        filas.append({
            "Variable": col,
            "Score_F_ANOVA": 0.0 if es_const else float(fv),
            "P_Value": 1.0 if es_const else float(pv),
            "No_Nulos_Train": int(train_aud[col].notna().sum()),
            "Cobertura_Train_Pct": round(float(train_aud[col].notna().mean() * 100.0), 2),
            "Valores_Unicos_Train": int(train_aud[col].nunique(dropna=True)),
            "Es_Fuga_Directa": col == "cantidad_incendios",
            "Constante_Tras_Imputacion": bool(es_const),
        })

    df_anova = pd.DataFrame(filas).sort_values(
        by=["P_Value", "Score_F_ANOVA"], ascending=[True, False]
    ).reset_index(drop=True)

    # BH descriptivo sobre las candidatas válidas, sin contar fuga ni constantes.
    mask_validas = ~df_anova["Es_Fuga_Directa"] & ~df_anova["Constante_Tras_Imputacion"]
    p_validas = df_anova.loc[mask_validas, "P_Value"].to_numpy()
    m = len(p_validas)
    ranks = np.arange(1, m + 1)
    q_bh = np.minimum.accumulate((p_validas * m / ranks)[::-1])[::-1]
    q_bh = np.minimum(q_bh, 1.0)
    df_anova["Q_Value_BH"] = np.nan
    df_anova.loc[mask_validas, "Q_Value_BH"] = q_bh
    return df_anova


def construir_atributos(train: pd.DataFrame, vars_origen: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Mismos rezagos y estacionalidad de main, utilizando exclusivamente meses anteriores."""
    tr = train.copy()

    for c in vars_origen:
        tr[c] = (tr[c].astype(float) if pd.api.types.is_bool_dtype(tr[c])
                 else pd.to_numeric(tr[c].astype(str).str.replace(",", ".", regex=False), errors="coerce"))
        tr[c] = tr[c].replace([np.inf, -np.inf], np.nan)

    panel = tr.set_index(["comuna", "fecha"]).sort_index()
    bloques = []
    for comuna, g in panel.groupby(level=0):
        sub = g.droplevel(0)[vars_origen]
        fechas = pd.date_range(sub.index.min(), sub.index.max(), freq="MS")
        sub = sub.reindex(fechas)
        sub["comuna"], sub["fecha"] = comuna, fechas
        bloques.append(sub)
    full = pd.concat(bloques, ignore_index=True).set_index(["comuna", "fecha"])

    derivadas = {}
    for c in vars_origen:
        vals = full[c]
        for lag in (1, 2, 3):
            derivadas[f"{c}_lag{lag}"] = vals.groupby(level=0).shift(lag)
        derivadas[f"{c}_mean3"] = derivadas[f"{c}_lag1"].groupby(level=0).transform(
            lambda x: x.rolling(3, min_periods=3).mean()
        )
    derivadas["mes_seno"] = np.sin(2 * np.pi * full.index.get_level_values("fecha").month / 12)
    derivadas["mes_coseno"] = np.cos(2 * np.pi * full.index.get_level_values("fecha").month / 12)
    historico = pd.DataFrame(derivadas, index=full.index).reset_index()

    nums = (
        [f"{c}_lag{lag}" for c in vars_origen for lag in (1, 2, 3)]
        + [f"{c}_mean3" for c in vars_origen]
        + ["mes_seno", "mes_coseno"]
    )
    cats = ["comuna"]
    tr = tr.merge(historico[["comuna", "fecha"] + nums], on=["comuna", "fecha"], how="left", sort=False, validate="one_to_one")
    return tr, nums, cats


def seleccionar(ranking: pd.DataFrame, alpha: float | None, train: pd.DataFrame) -> tuple[list[str], int]:
    validas = ranking.loc[~ranking["Es_Fuga_Directa"] & ~ranking["Constante_Tras_Imputacion"]].copy()
    if alpha is not None:
        validas = validas.loc[validas["P_Value"] <= alpha]
    # main ordena la tabla por p y F redondeados a 6 decimales.
    validas["_p"] = validas["P_Value"].round(6)
    validas["_f"] = validas["Score_F_ANOVA"].round(6)
    vars_origen = (validas.sort_values(["_p", "_f"], ascending=[True, False])["Variable"].tolist()
                   if alpha is not None else sorted(validas["Variable"].tolist()))
    n_anova = len(vars_origen)
    if VARIABLE_EXPERTA not in train.columns:
        raise ValueError(f"No existe variable experta requerida: {VARIABLE_EXPERTA}")
    if VARIABLE_EXPERTA not in vars_origen:
        vars_origen.append(VARIABLE_EXPERTA)
    return vars_origen, n_anova


def evaluar_cv_walkforward_logistica(train, folds, rank_global, ranks_fold, cfg):
    """Mismos folds y estimador de main; solo cambia el conjunto de variables."""
    obj = cfg["objetivo"]
    umbral = float(cfg["umbral"])
    c_grid = cfg["grid_logistica_C"]
    if len(c_grid) != 1:
        raise ValueError("La auditoría requiere un único C de referencia, idéntico para todos los escenarios")
    c_val = float(c_grid[0])
    escenarios = [("ANOVA", a) for a in UMBRALES_ALPHA] + [("SIN_ANOVA", None)]
    filas = []
    for modo in ("global_train", "por_fold"):
        for escenario, alpha in escenarios:
            for fold, itr, iva in folds:
                ranking = rank_global if modo == "global_train" else ranks_fold[fold]
                vars_origen, n_anova = seleccionar(ranking, alpha, train)
                tr, nums, cats = construir_atributos(train, vars_origen)
                pipe = crear_pipeline("logistica", nums, cats, cfg, {"modelo__C": c_val})
                feats = nums + cats
                with warnings.catch_warnings(record=True) as avisos:
                    warnings.simplefilter("always", ConvergenceWarning)
                    pipe.fit(tr.iloc[itr][feats], tr.iloc[itr][obj])
                convergencia = sum(issubclass(a.category, ConvergenceWarning) for a in avisos)
                for aviso in avisos:
                    if not issubclass(aviso.category, ConvergenceWarning):
                        warnings.warn(aviso.message, aviso.category)

                prob = pipe.predict_proba(tr.iloc[iva][feats])[:, 1]
                y_va = tr.iloc[iva][obj].to_numpy()
                filas.append({
                    "Modo_Seleccion": modo, "Escenario": escenario, "Alpha_ANOVA": alpha,
                    "Fold": int(fold), "N_Validacion": len(iva), "Positivos_Validacion": int(y_va.sum()),
                    "Vars_Filtro": n_anova, "Vars_Origen_Total": len(vars_origen),
                    "Atributos_Numericos": len(nums), "Variables_Origen": json.dumps(vars_origen, ensure_ascii=False),
                    "C_Logistica": c_val, "Umbral": umbral,
                    "Avisos_Convergencia": int(convergencia),
                    "Iteraciones_Logistica": int(pipe.named_steps["modelo"].n_iter_.max()),
                    **medir(y_va, prob, umbral),
                })
    return pd.DataFrame(filas)


def resumir(detalle: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for (modo, escenario, alpha), g in detalle.groupby(
        ["Modo_Seleccion", "Escenario", "Alpha_ANOVA"], dropna=False, sort=False
    ):
        filas.append({
            "Modo_Seleccion": modo, "Escenario": escenario, "Alpha_ANOVA": alpha,
            "Pliegues_Validos": len(g), "Folds_Con_Aviso_Convergencia": int((g.Avisos_Convergencia > 0).sum()),
            "Vars_Filtro_Media": g.Vars_Filtro.mean(),
            "Vars_Origen_Media": g.Vars_Origen_Total.mean(),
            "Atributos_Numericos_Media": g.Atributos_Numericos.mean(),
            "PR_AUC_CV": g.pr_auc.mean(), "ROC_AUC_CV": g.roc_auc.mean(),
            "Recall_CV_Pct": g.recall.mean() * 100,
            "Precision_CV_Pct": g.precision.mean() * 100,
            "F1_CV": g.f1.mean(), "Brier_CV": g.brier.mean(),
            "Balanced_Accuracy_CV": g.balanced_accuracy.mean(),
            "TP_Acum": g.tp.sum(), "FN_Acum": g.fn.sum(), "FP_Acum": g.fp.sum(), "TN_Acum": g.tn.sum(),
            "Recall_Acumulado_Pct": 100 * g.tp.sum() / (g.tp.sum() + g.fn.sum()),
        })
    resumen = pd.DataFrame(filas)
    # Deltas comparables dentro del mismo protocolo, no entre protocolos.
    for modo, grupo in resumen.groupby("Modo_Seleccion"):
        ref = grupo.loc[(grupo.Escenario == "ANOVA") & (grupo.Alpha_ANOVA == 0.04)].iloc[0]
        for metrica in ("PR_AUC_CV", "Recall_CV_Pct", "F1_CV", "Brier_CV", "FP_Acum"):
            resumen.loc[grupo.index, f"Delta_{metrica}_vs_Alpha004"] = grupo[metrica] - ref[metrica]
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description="Auditoría auxiliar ANOVA: solo TRAIN, sin evaluación de TEST.")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent / "configuracion.json"))
    ap.add_argument("--salida", default=str(Path(__file__).resolve().parent / "resultados_auditoria_anova"))
    args = ap.parse_args(argv)
    cfg = leer_config(args.config)
    salida = Path(args.salida).resolve()
    if salida == resolver(cfg, cfg["salida"]).resolve():
        raise ValueError("La auditoría no puede escribir en el directorio de resultados oficiales")
    salida.mkdir(parents=True, exist_ok=True)

    train, meta = cargar_y_separar_train(cfg)
    folds = generar_folds(train, cfg)
    print(f"Panel: {meta['n_total']} filas | TRAIN: {len(train)} (+{meta['positivos_train']}) | "
          f"Corte TEST: {meta['fecha_corte_test']} | Folds válidos: {[f[0] for f in folds]}")
    ranking = ejecutar_auditoria_anova_train(train, cfg)
    ranks_fold = {f: ejecutar_auditoria_anova_train(train.iloc[itr], cfg) for f, itr, _ in folds}
    ranking.to_csv(salida / "auditoria_anova_ranking_train.csv", index=False, encoding="utf-8")
    pd.concat([r.assign(Fold=f) for f, r in ranks_fold.items()], ignore_index=True).to_csv(
        salida / "auditoria_anova_ranking_por_fold.csv", index=False, encoding="utf-8")
    detalle = evaluar_cv_walkforward_logistica(train, folds, ranking, ranks_fold, cfg)
    detalle.to_csv(salida / "auditoria_metricas_por_fold.csv", index=False, encoding="utf-8")
    resumen = resumir(detalle)
    resumen.to_csv(salida / "auditoria_sensibilidad_alpha_cv.csv", index=False, encoding="utf-8")
    meta.update({
        "folds_validos": [f[0] for f in folds],
        "alpha_referencia": 0.04, "alphas": UMBRALES_ALPHA, "C": cfg["grid_logistica_C"][0],
        "sha256_excel": hashlib.sha256(resolver(cfg, cfg["datos_excel"]).read_bytes()).hexdigest(),
        "versiones": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "umbral": cfg["umbral"], "semilla": cfg["semilla"], "variable_experta": VARIABLE_EXPERTA,
        "nota": "global_train es comparabilidad retrospectiva con main; por_fold es validación temporal sin selección global. "
                "TEST no se evalúa. La limpieza estructural se limita al ámbito de ajuste; el conjunto puede diferir de main."
    })
    (salida / "auditoria_metadatos.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(resumen.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nArchivos exportados en {salida}")


if __name__ == "__main__":
    main()
