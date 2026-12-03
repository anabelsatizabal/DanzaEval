"""Descarga los 18 videos de AIST Dance Video Database y genera la lista de videos.

Uso:  python src/preparar_datos.py
"""
import os
import urllib.request

import pandas as pd

from config import CARPETA_VIDEOS, URL_BASE, ESTILOS, BAILARINES, PROFESOR, COREOGRAFIAS


def lista_videos():
    videos = []
    for g, bailarines in BAILARINES.items():
        for ch in COREOGRAFIAS:
            for d, musica in bailarines.items():
                nombre = f"{g}_sBM_c01_{d}_{musica}_{ch}"
                videos.append({"archivo": os.path.join(CARPETA_VIDEOS, nombre + ".mp4"), "nombre": nombre,
                               "estilo": ESTILOS[g], "coreografia": ch, "bailarin": d,
                               "rol": "profesor" if d == PROFESOR[g] else "estudiante",
                               "movimiento": f"{ESTILOS[g]} {ch}"})
    return videos


def descargar(videos):
    os.makedirs(CARPETA_VIDEOS, exist_ok=True)
    for v in videos:
        if not os.path.exists(v["archivo"]):
            urllib.request.urlretrieve(URL_BASE + v["nombre"] + ".mp4", v["archivo"])


if __name__ == "__main__":
    videos = lista_videos()
    descargar(videos)
    tabla = pd.DataFrame(videos)
    tabla.to_csv(os.path.join(CARPETA_VIDEOS, "videos.csv"), index=False)
    print(f"Videos listos en {CARPETA_VIDEOS}: {len(tabla)}")
    print(tabla.groupby(["estilo", "rol"]).size())
