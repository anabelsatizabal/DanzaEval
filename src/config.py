"""Parámetros generales de DanzaEval."""
import os

CARPETA_VIDEOS = os.environ.get("DANZAEVAL_VIDEOS", "data/videos_aist")
CARPETA_RESULTADOS = "resultados"

FPS_ANALISIS = 5      # fotogramas por segundo que se analizan
ANCHO = 640           # ancho al que se reduce cada fotograma
MAX_SEGUNDOS = 15     # duración máxima que se analiza de cada video
UMBRAL_PERSONA = 0.7  # confianza mínima para aceptar a la persona detectada
E_MAX = 60.0          # error angular (grados) que equivale a 0 % de similitud

URL_BASE = "https://aistdancedb.ongaaccel.jp/v1.0.0/video/2M/"
ESTILOS = {"gBR": "Break", "gJB": "Ballet Jazz"}
BAILARINES = {"gBR": {"d04": "mBR0", "d05": "mBR0", "d06": "mBR2"},
              "gJB": {"d07": "mJB0", "d08": "mJB0", "d09": "mJB2"}}
PROFESOR = {"gBR": "d04", "gJB": "d07"}
COREOGRAFIAS = ["ch01", "ch02", "ch03"]
