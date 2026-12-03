"""Interfaz gráfica de DanzaEval con Gradio.

Uso:  python src/app.py          (abre la interfaz en el navegador)
      python src/app.py --share  (además genera un enlace público)
"""
import sys

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import ANCHO
from preparar_datos import lista_videos, descargar
from pose import procesar_video, dibujar_esqueleto
from comparacion import caracteristicas, analizar
from evaluar import calcular_poses

videos = lista_videos()
descargar(videos)
POSES = calcular_poses(videos)
ARCHIVO = {v["nombre"]: v["archivo"] for v in videos}
REFERENCIAS = {v["movimiento"]: v["nombre"] for v in videos if v["rol"] == "profesor"}
ESTUDIANTES = {f'{v["movimiento"]} · bailarín {v["bailarin"]}': v["nombre"] for v in videos if v["rol"] == "estudiante"}


def fotograma(archivo, pose, k):
    cap = cv2.VideoCapture(archivo)
    cap.set(cv2.CAP_PROP_POS_FRAMES, pose["indices"][k])
    ok, f = cap.read()
    cap.release()
    f = cv2.cvtColor(cv2.resize(f, None, fx=ANCHO / f.shape[1], fy=ANCHO / f.shape[1]), cv2.COLOR_BGR2RGB)
    return dibujar_esqueleto(f, pose["puntos"][k])


def imagen_comparacion(arch_est, pose_est, arch_ref, pose_ref, camino, n=4):
    sel = camino[np.linspace(0, len(camino) - 1, n).astype(int)]
    arriba = np.hstack([fotograma(arch_est, pose_est, i) for i, _ in sel])
    abajo = np.hstack([fotograma(arch_ref, pose_ref, j) for _, j in sel])
    img = np.vstack([arriba, abajo])
    cv2.putText(img, "ESTUDIANTE", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 0), 3)
    cv2.putText(img, "PROFESOR", (10, arriba.shape[0] + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 0), 3)
    return img


def grafica_partes(r):
    fig, ax = plt.subplots(figsize=(5, 3))
    partes = r["similitud_partes"]
    ax.barh(list(partes), list(partes.values()),
            color=["#d9534f" if p in r["partes_a_corregir"] else "#5cb85c" for p in partes])
    ax.set_xlim(0, 100); ax.set_xlabel("similitud (%)"); ax.axvline(r["similitud_global"], ls="--", c="gray")
    plt.tight_layout(); plt.close(fig)
    return fig


def ui_analizar(opcion, video_subido, movimiento, nombre):
    if video_subido:
        archivo = video_subido
        pose = procesar_video(archivo)
        pose["angulos"] = caracteristicas(pose["puntos"])
    else:
        archivo, pose = ARCHIVO[ESTUDIANTES[opcion]], POSES[ESTUDIANTES[opcion]]
    refs = {m: POSES[n]["angulos"] for m, n in REFERENCIAS.items()}
    r, camino = analizar(pose["angulos"], refs, movimiento, pose["puntos"], nombre or "Estudiante")
    texto = (f"### Similitud con la referencia: **{r['similitud_global']} %**\n"
             f"Movimiento reconocido: **{r['movimiento_reconocido']}** (confianza {r['confianza']:.2f})\n\n"
             f"Corregir: **{', '.join(r['partes_a_corregir'])}**")
    if r["alertas"]:
        texto += "\n\nAlertas: " + " · ".join(r["alertas"])
    nombre_ref = REFERENCIAS[movimiento]
    img = imagen_comparacion(archivo, pose, ARCHIVO[nombre_ref], POSES[nombre_ref], camino)
    return texto, grafica_partes(r), img, r


with gr.Blocks(title="DanzaEval") as demo:
    gr.Markdown("# DanzaEval\nEvaluación de movimientos de danza frente a la referencia del profesor")
    with gr.Row():
        with gr.Column(scale=1):
            nombre = gr.Textbox(label="Estudiante", value="Estudiante 01")
            opcion = gr.Dropdown(list(ESTUDIANTES), value=list(ESTUDIANTES)[0], label="Video del estudiante")
            subido = gr.Video(label="…o sube un video (cuerpo completo, 5 a 15 s)")
            movimiento = gr.Dropdown(list(REFERENCIAS), value=list(REFERENCIAS)[0], label="Referencia del profesor")
            boton = gr.Button("Analizar", variant="primary")
        with gr.Column(scale=2):
            resumen_md = gr.Markdown()
            grafica = gr.Plot(label="Similitud por parte del cuerpo")
    comparacion = gr.Image(label="Fotogramas alineados (arriba estudiante, abajo profesor)")
    salida_json = gr.JSON(label="Resultado (JSON)")
    boton.click(ui_analizar, [opcion, subido, movimiento, nombre], [resumen_md, grafica, comparacion, salida_json])

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
