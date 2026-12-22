# Auditoría auxiliar de sensibilidad ANOVA — ejecución del 22-12-2026

Base: commit de main `415033186297d344033f49481b9ad41f1a53d1f6`. Se utilizó el Excel consolidado de ese commit (sin regenerar ETL).

- SHA-256 del Excel: `0df5e4046f801db0a7de228b9b68dc2da5fd1ae2c84404b4d9665dbb9eebf3c1`.
- Panel: 2736 registros, TRAIN: 1912 (36 positivos); corte cronológico: 2021-05-01. TEST no evaluado.
- Folds válidos: 2, 3 y 4; 712 predicciones de validación, 12 positivos reales. Fold 1 omitido porque su ventana de validación no tiene positivos.
- Versiones: numpy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0.
- Regresión logística L2 balanceada, C=0.1, umbral de clasificación 0.675, semilla 42; 72 ajustes (24 escenarios × 3 folds).
- El ranking global contiene 53 variables evaluadas (52 admisibles tras excluir cantidad_incendios). La referencia usa 9 variables de origen (8 por ANOVA y humedad por criterio experto), 38 atributos numéricos más comuna.

## Resultados completos

PR-AUC = media de average precision por fold. Recall acumulado = TP / (TP + FN). Número de variables de origen: media por fold. Avisos = folds con advertencia de convergencia.

### global_train

| Escenario | Variables | PR-AUC | Recall acumulado | TP | FN | FP | TN | Avisos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0005 | 7.00 | 0.3654 | 83.33% | 10 | 2 | 83 | 617 | 0 |
| 0.001 | 8.00 | 0.4166 | 83.33% | 10 | 2 | 75 | 625 | 0 |
| 0.005 | 9.00 | 0.4787 | 91.67% | 11 | 1 | 110 | 590 | 0 |
| 0.01 | 9.00 | 0.4787 | 91.67% | 11 | 1 | 110 | 590 | 0 |
| 0.02 | 9.00 | 0.4787 | 91.67% | 11 | 1 | 110 | 590 | 0 |
| 0.03 | 9.00 | 0.4787 | 91.67% | 11 | 1 | 110 | 590 | 0 |
| **0.04 (referencia)** | 9.00 | 0.4787 | 91.67% | 11 | 1 | 110 | 590 | 0 |
| 0.05 | 9.00 | 0.4787 | 91.67% | 11 | 1 | 110 | 590 | 0 |
| 0.06 | 10.00 | 0.4353 | 91.67% | 11 | 1 | 101 | 599 | 2 |
| 0.08 | 11.00 | 0.2530 | 83.33% | 10 | 2 | 141 | 559 | 2 |
| 0.1 | 11.00 | 0.2530 | 83.33% | 10 | 2 | 141 | 559 | 2 |
| Sin ANOVA | 52.00 | 0.0475 | 0.00% | 0 | 12 | 56 | 644 | 0 |

### por_fold

| Escenario | Variables | PR-AUC | Recall acumulado | TP | FN | FP | TN | Avisos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0005 | 17.67 | 0.0173 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| 0.001 | 18.33 | 0.0173 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| 0.005 | 19.33 | 0.0173 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| 0.01 | 19.33 | 0.0173 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| 0.02 | 19.33 | 0.0173 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| 0.03 | 19.33 | 0.0173 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| **0.04 (referencia)** | 20.00 | 0.0173 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| 0.05 | 21.67 | 0.0235 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| 0.06 | 22.00 | 0.0233 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| 0.08 | 22.33 | 0.0233 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| 0.1 | 22.67 | 0.0226 | 0.00% | 0 | 12 | 56 | 644 | 0 |
| Sin ANOVA | 37.00 | 0.0475 | 0.00% | 0 | 12 | 56 | 644 | 0 |

## Interpretación

- En el protocolo global histórico, alpha 0.04 reproduce TP=11, FN=1, FP=110, TN=590. Frente al conjunto sin ANOVA (52 variables), la referencia tiene PR-AUC y recall acumulado claramente superiores con menos variables. Es evidencia descriptiva a favor de la parsimonia de la selección híbrida bajo el protocolo histórico.
- Los alpha 0.005, 0.01, 0.02, 0.03, 0.04 y 0.05 seleccionan el mismo conjunto y tienen resultados idénticos: no existe evidencia para afirmar que 0.04 es el único corte óptimo.
- La selección por fold (más rigurosa temporalmente) no reproduce el desempeño global: con 0.04 la PR-AUC es 0.0173 y el recall acumulado 0%; sin ANOVA la PR-AUC es 0.0475 y el recall acumulado también es 0%. Por tanto, no establece una mejora robusta atribuible a ANOVA. La validación global utiliza información de etiquetas futuras respecto a cada fold y es exploratoria.
- Los escenarios globales alpha 0.06, 0.08 y 0.10 presentan dos avisos de convergencia cada uno (se mantienen las 2000 iteraciones del pipeline oficial). Interpretar esas comparaciones con cautela.
- No se modifican los resultados oficiales ni se vuelve a utilizar TEST. Con 12 positivos en validación, los resultados son sensibles a cambios de pocos casos; no corresponden a una demostración de causalidad o generalización.
