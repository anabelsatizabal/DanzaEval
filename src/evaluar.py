"""Evaluación: compara los 12 videos de estudiantes con las 6 referencias del profesor.

Uso:  python src/evaluar.py
Guarda las poses en data/poses.npz y las métricas en resultados/.
"""
import os
import time

import numpy as np
import pandas as pd

from config import CARPETA_VIDEOS, CARPETA_RESULTADOS
from preparar_datos import lista_videos, descargar
from pose import procesar_video
from comparacion import caracteristicas, comparar


def calcular_poses(videos, ruta_cache=os.path.join(CARPETA_VIDEOS, "poses.npz")):
    if os.path.exists(ruta_cache):
        datos = np.load(ruta_cache, allow_pickle=True)
        return {k: datos[k].item() for k in datos.files}
    poses = {}
    for v in videos:
        r = procesar_video(v["archivo"])
        r["angulos"] = caracteristicas(r["puntos"])
        poses[v["nombre"]] = r
    np.savez(ruta_cache, **{k: np.array(v, dtype=object) for k, v in poses.items()})
    return poses


def evaluar(videos, poses):
    referencias = {v["movimiento"]: v["nombre"] for v in videos if v["rol"] == "profesor"}
    filas = []
    for v in [v for v in videos if v["rol"] == "estudiante"]:
        for m, r in referencias.items():
            g, partes, _ = comparar(poses[v["nombre"]]["angulos"], poses[r]["angulos"])
            mismo_estilo = m.split(" ch")[0] == v["estilo"]
            tipo = "misma coreografía" if m == v["movimiento"] else ("otra coreografía, mismo estilo" if mismo_estilo else "otro estilo")
            filas.append({"estudiante": f'{v["movimiento"]} {v["bailarin"]}', "real": v["movimiento"],
                          "referencia": m, "tipo": tipo, "similitud": g, **partes})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    inicio = time.time()
    videos = lista_videos()
    descargar(videos)
    poses = calcular_poses(videos)
    res = evaluar(videos, poses)
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

    matriz = res.pivot(index="estudiante", columns="referencia", values="similitud").round(1)
    matriz.to_csv(os.path.join(CARPETA_RESULTADOS, "matriz_similitud.csv"))
    resumen = res.groupby("tipo")[["similitud", "brazos", "piernas", "tronco"]].mean().round(1)
    resumen.to_csv(os.path.join(CARPETA_RESULTADOS, "similitud_por_tipo.csv"))

    mejor = res.loc[res.groupby("estudiante")["similitud"].idxmax()]
    acierto = (mejor["referencia"] == mejor["real"]).mean()
    print(matriz, "\n")
    print(resumen, "\n")
    print(f"Reconocimiento del movimiento: {acierto:.0%} ({(mejor['referencia'] == mejor['real']).sum()} de {len(mejor)})")
    print(f"Tiempo: {(time.time() - inicio) / 60:.1f} min")
