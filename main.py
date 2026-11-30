"""Punto de entrada del Proyecto Parcial 2 - Extracción de Conocimiento en Bases de Datos.

Uso:
    python main.py              # ejecuta todas las fases y genera el informe PDF
    python main.py etl          # solo Fase 1
    python main.py fase2        # solo Fase 2
    python main.py fraude churn red   # solo los casos indicados (Fase 3)
    python main.py informe      # solo regenera el PDF a partir de los resultados guardados
"""
import sys

from src import caracterizacion, caso_churn, caso_fraude, caso_red, etl, informe_pdf
from src.utils import cronometro

PASOS = {
    "etl": ("Fase 1 - ETL", etl.ejecutar_etl),
    "fase2": ("Fase 2 - Caracterización de variables", caracterizacion.ejecutar_caracterizacion),
    "fraude": ("Fase 3 - Caso A: Detección de fraude", caso_fraude.ejecutar),
    "churn": ("Fase 3 - Caso B: Abandono de clientes", caso_churn.ejecutar),
    "red": ("Fase 3 - Caso C: Estabilidad de red eléctrica", caso_red.ejecutar),
    "informe": ("Generación del informe PDF", informe_pdf.generar),
}

if __name__ == "__main__":
    pedidos = sys.argv[1:] or list(PASOS)
    for p in pedidos:
        if p not in PASOS:
            sys.exit(f"Paso desconocido: {p}. Opciones: {', '.join(PASOS)}")
        nombre, funcion = PASOS[p]
        with cronometro(nombre):
            funcion()
