"""Orquestador AFG1: datos raw -> INE-CONAF -> NASA -> modelamiento.

Rama auxiliar: --auditoria-anova ejecuta solo el experimento sobre el Excel
consolidado existente, sin regenerarlo ni evaluar el conjunto TEST reservado.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--auditoria-anova":
        from AFG1_pipeline.auditoria_sensibilidad_anova import main as ejecutar_auditoria
        ejecutar_auditoria(args[1:])
        return
    if args:
        raise SystemExit("Uso: python main.py [--auditoria-anova [--config ARCHIVO] [--salida DIRECTORIO]]")

    from utils.unificacion import main as ejecutar_unificacion
    from utils.nasa import descargar_todas_variables_nasa_valparaiso
    from utils.actualizar_afg1_clima_valparaiso import ejecutar as actualizar_variables_clima
    from AFG1_pipeline.pipeline_afg1 import main as ejecutar_modelo

    print("[1/4] Unificación INE-CONAF", flush=True)
    ejecutar_unificacion([])
    print("[2/4] Descarga NASA", flush=True)
    descargar_todas_variables_nasa_valparaiso('20150101', '20241231')
    print("[3/4] Integración climática Valparaíso", flush=True)
    actualizar_variables_clima()
    print("[4/4] Modelamiento y validación temporal", flush=True)
    ejecutar_modelo(["--config", str(ROOT / "AFG1_pipeline" / "configuracion.json")])


if __name__ == "__main__":
    main()
