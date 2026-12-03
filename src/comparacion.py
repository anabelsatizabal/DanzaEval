"""Ángulos del cuerpo, alineamiento DTW y porcentaje de similitud."""
import numpy as np
import pandas as pd

from config import E_MAX

ANGULOS = {"codo izq": (5, 7, 9), "codo der": (6, 8, 10), "hombro izq": (11, 5, 7), "hombro der": (12, 6, 8),
           "cadera izq": (5, 11, 13), "cadera der": (6, 12, 14), "rodilla izq": (11, 13, 15), "rodilla der": (12, 14, 16)}
NOMBRES = list(ANGULOS) + ["tronco", "hombros"]
PARTES = {"brazos": ["codo izq", "codo der", "hombro izq", "hombro der"],
          "piernas": ["cadera izq", "cadera der", "rodilla izq", "rodilla der"],
          "tronco": ["tronco", "hombros"]}


def angulo(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def caracteristicas(puntos):
    """Convierte los puntos [T, 17, 3] en 10 ángulos por fotograma [T, 10]."""
    xy = puntos[:, :, :2]
    cols = [angulo(xy[:, a], xy[:, b], xy[:, c]) for a, b, c in ANGULOS.values()]
    hombros, caderas = xy[:, [5, 6]].mean(1), xy[:, [11, 12]].mean(1)
    tronco = hombros - caderas
    cols.append(np.degrees(np.arctan2(tronco[:, 0], -tronco[:, 1])))             # inclinación respecto a la vertical
    linea = xy[:, 6] - xy[:, 5]
    cols.append(np.degrees(np.arctan2(linea[:, 1], np.abs(linea[:, 0]) + 1e-6)))  # inclinación de los hombros
    f = pd.DataFrame(np.stack(cols, 1), columns=NOMBRES)
    f = f.interpolate(limit_direction="both").rolling(3, center=True, min_periods=1).mean()
    return f.to_numpy(np.float32)


def dtw(A, B):
    """Camino de alineamiento entre dos secuencias de ángulos [n, 10] y [m, 10].
    Costo local: diferencia angular media entre dos fotogramas."""
    n, m = len(A), len(B)
    costo = np.abs(A[:, None, :] - B[None, :, :]).mean(-1)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = costo[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, camino = n, m, []
    while i > 0 and j > 0:
        camino.append((i - 1, j - 1))
        k = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return np.array(camino[::-1])


def a_porcentaje(error):
    return float(np.clip(100 * (1 - error / E_MAX), 0, 100))


def comparar(ang_est, ang_ref):
    """Similitud global y por parte del cuerpo entre estudiante y referencia."""
    camino = dtw(ang_est, ang_ref)
    dif = np.abs(ang_est[camino[:, 0]] - ang_ref[camino[:, 1]])
    partes = {p: a_porcentaje(dif[:, [NOMBRES.index(n) for n in cols]].mean()) for p, cols in PARTES.items()}
    return a_porcentaje(dif.mean()), partes, camino


def analizar(ang_est, referencias, movimiento, puntos=None, estudiante="Estudiante"):
    """Resultado en JSON. referencias = {movimiento: ángulos del profesor}."""
    alertas = []
    if puntos is not None:
        detectado = ~np.isnan(puntos[:, 0, 0])
        if detectado.mean() < 0.8:
            alertas.append("No se detecta a la persona en muchos fotogramas")
        elif np.nanmean(puntos[detectado][:, 15:17, 2]) < 1.0:
            alertas.append("Cuerpo incompleto: los pies se ven poco")
    sims = {m: comparar(ang_est, r) for m, r in referencias.items()}
    global_, partes, camino = sims[movimiento]
    reconocido = max(sims, key=lambda m: sims[m][0])
    s = np.array([sims[m][0] for m in sims])
    prob = np.exp(s / 5) / np.exp(s / 5).sum()
    confianza = float(prob[list(sims).index(reconocido)])
    if confianza < 0.6:
        alertas.append("Confianza baja en el movimiento reconocido: revisión manual")
    return {"estudiante": estudiante, "movimiento_referencia": movimiento,
            "movimiento_reconocido": reconocido, "confianza": round(confianza, 2),
            "similitud_global": round(global_, 1),
            "similitud_partes": {p: round(v, 1) for p, v in partes.items()},
            "partes_a_corregir": [p for p, v in partes.items() if v < global_ - 3 or v < 60] or [min(partes, key=partes.get)],
            "alertas": alertas}, camino
