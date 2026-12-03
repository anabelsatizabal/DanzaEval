"""Lectura de video y estimación de pose con Keypoint R-CNN (torchvision)."""
import cv2
import numpy as np
import torch
from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights

from config import FPS_ANALISIS, ANCHO, MAX_SEGUNDOS, UMBRAL_PERSONA

device = "cuda" if torch.cuda.is_available() else "cpu"

PUNTOS = ["nariz", "ojo izq", "ojo der", "oreja izq", "oreja der", "hombro izq", "hombro der", "codo izq", "codo der",
          "muñeca izq", "muñeca der", "cadera izq", "cadera der", "rodilla izq", "rodilla der", "tobillo izq", "tobillo der"]
ESQUELETO = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

_modelo = None


def cargar_modelo():
    global _modelo
    if _modelo is None:
        _modelo = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT, min_size=480).eval().to(device)
    return _modelo


def leer_fotogramas(ruta, fps=FPS_ANALISIS, max_seg=MAX_SEGUNDOS):
    """Devuelve los fotogramas RGB reducidos a ANCHO y su índice en el video original."""
    cap = cv2.VideoCapture(ruta)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    paso = max(1, round(fps_video / fps))
    fotogramas, indices, i = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok or i / fps_video > max_seg:
            break
        if i % paso == 0:
            escala = ANCHO / f.shape[1]
            fotogramas.append(cv2.cvtColor(cv2.resize(f, None, fx=escala, fy=escala), cv2.COLOR_BGR2RGB))
            indices.append(i)
        i += 1
    cap.release()
    return fotogramas, indices


@torch.no_grad()
def estimar_pose(fotogramas, lote=8):
    """Matriz [T, 17, 3] con x, y y confianza de cada punto (NaN si no hay persona)."""
    modelo = cargar_modelo()
    puntos = np.full((len(fotogramas), 17, 3), np.nan, np.float32)
    for k in range(0, len(fotogramas), lote):
        x = [torch.from_numpy(f).permute(2, 0, 1).float().div(255).to(device) for f in fotogramas[k:k + lote]]
        for j, s in enumerate(modelo(x)):
            if len(s["scores"]) and s["scores"][0] > UMBRAL_PERSONA:
                p = s["keypoints"][0].cpu().numpy()
                puntos[k + j, :, :2] = p[:, :2]
                puntos[k + j, :, 2] = s["keypoints_scores"][0].cpu().numpy()
    return puntos


def dibujar_esqueleto(img, p, color=(0, 255, 0)):
    img = img.copy()
    if np.isnan(p[0, 0]):
        return img
    for a, b in ESQUELETO:
        cv2.line(img, tuple(int(v) for v in p[a, :2]), tuple(int(v) for v in p[b, :2]), color, 3)
    for x, y, _ in p[5:]:
        cv2.circle(img, (int(x), int(y)), 4, (255, 0, 0), -1)
    return img


def procesar_video(ruta):
    fotogramas, indices = leer_fotogramas(ruta)
    return {"puntos": estimar_pose(fotogramas), "indices": indices}
