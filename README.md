# DanzaEval: evaluación de movimientos de danza mediante visión computacional

Proyecto final de **Procesamiento Digital de Imágenes** · Universidad Autónoma de Occidente · 2026-2
Profesor: Nicolás Llanos Neuta · Estudiante: Anabel Satizabal Alvarez
Macroproyecto: *Análisis de la Expresión Humana en el Arte y la Cultura*

DanzaEval compara la ejecución de un movimiento de danza de un estudiante con la de su profesor. A partir de un video estima la pose, calcula los ángulos del cuerpo, alinea las dos ejecuciones en el tiempo y muestra en una interfaz el porcentaje de similitud y las partes del cuerpo a corregir.

![Póster](docs/poster.png)

## Contenido

1. [Descripción del proyecto](#1-descripción-del-proyecto)
2. [Estructura del repositorio](#2-estructura-del-repositorio)
3. [Requisitos e instalación](#3-requisitos-e-instalación)
4. [Datos](#4-datos)
5. [Arquitectura del sistema](#5-arquitectura-del-sistema)
6. [Metodología](#6-metodología)
7. [Modelo, función de costo y entrenamiento](#7-modelo-función-de-costo-y-entrenamiento)
8. [Implementación y uso](#8-implementación-y-uso)
9. [Interfaz gráfica](#9-interfaz-gráfica)
10. [Métricas de evaluación](#10-métricas-de-evaluación)
11. [Resultados y análisis](#11-resultados-y-análisis)
12. [Conclusiones](#12-conclusiones)

## 1. Descripción del proyecto

**Problemática.** En las clases de danza, saber si un estudiante ejecuta bien un movimiento depende solo de la observación del profesor. Con muchos estudiantes esto toma tiempo, es difícil de cuantificar y la retroalimentación suele ser general ("mejora los brazos") en lugar de señalar qué parte del cuerpo corregir.

**Justificación.** Un sistema que compare la ejecución del estudiante con la del profesor da un criterio objetivo y repetible, y ayuda a dar una retroalimentación más precisa. Solo necesita un video, sin sensores ni trajes de captura de movimiento.

**Usuario.** Profesor de danza de una academia o de un curso de iniciación.

**Objetivo general.** Desarrollar un sistema de visión computacional que compare la ejecución de un movimiento de danza de un estudiante con la de un profesor y muestre en una interfaz gráfica el porcentaje de similitud y las partes del cuerpo a corregir.

**Objetivos específicos.**
1. Estimar la pose del bailarín en cada fotograma de un video.
2. Comparar las ejecuciones con ángulos del cuerpo y alineamiento temporal (DTW).
3. Evaluar el sistema con videos reales e integrarlo en una interfaz gráfica.

## 2. Estructura del repositorio

```
DanzaEval/
├── README.md
├── requirements.txt
├── notebooks/
│   └── DanzaEval_Demo.ipynb      # sistema completo, ejecutado en Colab (con resultados)
├── src/
│   ├── config.py                 # parámetros (fps, ancho, E_MAX, videos)
│   ├── preparar_datos.py         # descarga del dataset
│   ├── pose.py                   # lectura de video y Keypoint R-CNN
│   ├── comparacion.py            # ángulos, DTW, similitud y resultado JSON
│   ├── evaluar.py                # evaluación y métricas
│   └── app.py                    # interfaz gráfica (Gradio)
├── data/
│   └── README.md                 # cómo obtener los videos (no se suben a GitHub)
├── resultados/                   # métricas y figuras de la evaluación
├── interfaz/                     # prototipo de diseño de la interfaz
└── docs/                         # póster y presentación
```

## 3. Requisitos e instalación

* Python 3.10 o superior.
* GPU recomendada (con GPU T4 la evaluación completa tarda unos 3 minutos; sin GPU, unos 20 a 30).

```bash
# descargar o clonar este repositorio y, dentro de la carpeta:
pip install -r requirements.txt
```

La forma más sencilla es abrir `notebooks/DanzaEval_Demo.ipynb` en **Google Colab** (*Entorno de ejecución → Cambiar tipo de entorno → GPU T4 → Ejecutar todas*): instala lo que falta y descarga los datos solo.

## 4. Datos

El dataset propio no estuvo disponible, así que usé videos públicos de la **AIST Dance Video Database** (danza básica, cámara frontal). En AIST varios bailarines ejecutan la misma coreografía, lo que permite simular a un profesor y a sus estudiantes.

| Estilo | Profesor (referencia) | Estudiantes | Coreografías |
|---|---|---|---|
| Break | d04 | d05, d06 | ch01, ch02, ch03 |
| Ballet Jazz | d07 | d08, d09 | ch01, ch02, ch03 |

* 18 videos de 10 a 12 s (1920×1080, 60 fps): 6 del profesor (referencias) y 12 de estudiantes.
* d06 y d09 bailaron con una música de otro tempo, lo que sirve para probar el alineamiento.

**Cómo preparar el dataset.** Los videos no se suben a GitHub:
* `python src/preparar_datos.py` los descarga desde el sitio oficial de AIST a `data/videos_aist/`.
* También se pueden descargar a mano desde el sitio oficial (acceso público): https://aistdancedb.ongaaccel.jp/

Más detalles en [`data/README.md`](data/README.md).

![Pose estimada](resultados/pose_estimada.png)

## 5. Arquitectura del sistema

```mermaid
flowchart LR
    A[01 Video del estudiante<br/>MP4] --> B[02 Preproceso<br/>5 fps, 640 px]
    R[Video de referencia<br/>del profesor] --> B
    B --> C[03 Inferencia<br/>Keypoint R-CNN: 17 puntos]
    C --> D[04 Posproceso<br/>10 ángulos + DTW]
    D --> E[Resultado JSON<br/>similitud · partes · movimiento]
    E --> F[05 Interfaz Gradio<br/>decisión del profesor]
```

| Bloque | Entrada | Salida | Archivo |
|---|---|---|---|
| 01 Datos | video del estudiante y del profesor | archivos MP4 | `preparar_datos.py` |
| 02 Preproceso | video | fotogramas RGB a 5 fps y 640 px de ancho | `pose.py` |
| 03 Inferencia | fotogramas | matriz [T, 17, 3]: x, y y confianza de cada punto | `pose.py` |
| 04 Posproceso | puntos del estudiante y de la referencia | ángulos [T, 10], camino DTW y % de similitud | `comparacion.py` |
| 05 Interfaz | resultado JSON | similitud, partes a corregir, esqueleto y JSON | `app.py` |

Salida del sistema:

```json
{
  "estudiante": "Estudiante d05",
  "movimiento_referencia": "Break ch01",
  "movimiento_reconocido": "Break ch01",
  "confianza": 0.85,
  "similitud_global": 84.4,
  "similitud_partes": {"brazos": 74.9, "piernas": 88.8, "tronco": 94.4},
  "partes_a_corregir": ["brazos"],
  "alertas": []
}
```

## 6. Metodología

1. **Preprocesamiento.** Se toman 5 fotogramas por segundo (unos 60 por video) y se reducen a 640 px de ancho.
2. **Estimación de pose.** Keypoint R-CNN detecta 17 puntos del cuerpo en cada fotograma. Se toma la persona con mayor confianza (mínimo 0,7).
3. **Características.** Cada fotograma se representa con 10 ángulos: codos, hombros, caderas y rodillas (izquierda y derecha), inclinación del tronco e inclinación de los hombros. Los ángulos no dependen de la posición ni de la estatura del bailarín. Los fotogramas sin detección se interpolan y la serie se suaviza con una media móvil de 3.
4. **Alineamiento.** Dos bailarines no hacen el paso al mismo ritmo, así que las dos secuencias se alinean con *Dynamic Time Warping* (DTW).
5. **Similitud.** Con la diferencia angular media sobre el camino de DTW se calcula el porcentaje de similitud, global y por parte del cuerpo (brazos, piernas, tronco). Las partes por debajo de la similitud global se marcan para corregir.
6. **Reconocimiento.** El movimiento reconocido es la referencia del profesor con mayor similitud.

## 7. Modelo, función de costo y entrenamiento

### Modelo de pose

Uso **Keypoint R-CNN** (ResNet-50 + FPN) de torchvision, preentrenado en COCO para detectar 17 puntos del cuerpo. Es una extensión de Mask R-CNN: además de la caja de cada persona, una cabeza predice un mapa de 56×56 por cada punto.

Su función de costo en el entrenamiento original es la suma de cuatro términos:

$$\mathcal{L} = \mathcal{L}_{RPN} + \mathcal{L}_{cls} + \mathcal{L}_{box} + \mathcal{L}_{kp}$$

* $\mathcal{L}_{RPN}$: propuestas de regiones (objeto/fondo y ajuste de la caja).
* $\mathcal{L}_{cls}$: entropía cruzada de la clase (persona o fondo).
* $\mathcal{L}_{box}$: Smooth L1 del ajuste de la caja.
* $\mathcal{L}_{kp}$: entropía cruzada sobre las 56×56 posiciones del mapa de cada punto, cuyo objetivo es la posición real del punto.

### Función de costo de la comparación

El costo entre el fotograma $i$ del estudiante y el $j$ del profesor es la diferencia angular media:

$$c(i, j) = \frac{1}{10} \sum_{k=1}^{10} \left| \theta_k^{est}(i) - \theta_k^{ref}(j) \right|$$

DTW busca el camino de menor costo acumulado:

$$D(i, j) = c(i, j) + \min\{D(i-1, j),\ D(i, j-1),\ D(i-1, j-1)\}$$

Con el error medio $E$ sobre ese camino:

$$\text{similitud} = 100 \cdot \left(1 - \frac{E}{E_{max}}\right), \qquad E_{max} = 60°$$

### Entrenamiento

El sistema **no necesita entrenamiento propio**: el modelo de pose ya viene entrenado y la comparación con DTW no tiene parámetros que aprender. Lo que hace el papel del entrenamiento es:

1. **Registrar las referencias del profesor.** Cada video del profesor pasa por pose y ángulos y queda guardado como referencia (`src/evaluar.py` guarda las poses en `data/videos_aist/poses.npz`). Para agregar un movimiento nuevo basta con agregar el video del profesor a la lista de `preparar_datos.py`.
2. **Ajustar los parámetros** en `src/config.py`: `E_MAX` (escala del porcentaje), `FPS_ANALISIS` y `UMBRAL_PERSONA`.

Con el dataset propio, el siguiente paso sería entrenar una CNN que reconozca el movimiento (giro, salto, paso lateral) y reemplace el reconocimiento por la referencia más parecida.

## 8. Implementación y uso

**Funciones principales**

| Función | Archivo | Qué hace |
|---|---|---|
| `leer_fotogramas(ruta)` | `pose.py` | lee el video y toma 5 fotogramas por segundo |
| `estimar_pose(fotogramas)` | `pose.py` | devuelve los 17 puntos del cuerpo por fotograma |
| `caracteristicas(puntos)` | `comparacion.py` | calcula los 10 ángulos |
| `dtw(A, B)` | `comparacion.py` | alinea dos secuencias de ángulos |
| `comparar(est, ref)` | `comparacion.py` | similitud global y por parte del cuerpo |
| `analizar(...)` | `comparacion.py` | resultado JSON que usa la interfaz |

**Ejecutar desde la terminal** (desde la carpeta del repositorio):

```bash
python src/preparar_datos.py    # 1. descarga los videos
python src/evaluar.py           # 2. pose de los 18 videos, métricas en resultados/
python src/app.py --share       # 3. interfaz gráfica
```

**Usar el modelo con un video propio**

```python
import sys; sys.path.append("src")
from pose import procesar_video
from comparacion import caracteristicas, analizar

est = procesar_video("mi_video.mp4")
ref = procesar_video("data/videos_aist/gBR_sBM_c01_d04_mBR0_ch01.mp4")
resultado, _ = analizar(caracteristicas(est["puntos"]), {"Break ch01": caracteristicas(ref["puntos"])},
                        "Break ch01", est["puntos"], "Estudiante 01")
print(resultado)
```

El video debe mostrar a una sola persona de cuerpo completo, con la cámara fija y de frente.

## 9. Interfaz gráfica

La interfaz está hecha con **Gradio** (`src/app.py` y la sección 7 del notebook). En Colab genera un enlace público temporal (`https://....gradio.live`).

**Funcionalidades**
* Elegir el video del estudiante de la lista o subir uno propio (cuerpo completo, 5 a 15 s).
* Elegir la referencia del profesor y pulsar **Analizar**.
* Ver el % de similitud global, el movimiento reconocido y su confianza, las partes a corregir, las barras por parte del cuerpo, los fotogramas del estudiante y del profesor alineados con el esqueleto y el resultado en JSON.
* Alertas: persona no detectada, cuerpo incompleto o confianza baja.

**Instrucciones de uso**
1. Ejecutar el notebook en Colab (o `python src/app.py`).
2. Abrir el enlace de la interfaz.
3. Escribir el nombre del estudiante, elegir su video y la referencia.
4. Pulsar **Analizar** y revisar el resultado.

Prototipo de diseño de la interfaz:

| Inicio | Nueva evaluación | Resultado |
|---|---|---|
| ![](interfaz/prototipo_inicio.png) | ![](interfaz/prototipo_nueva_evaluacion.png) | ![](interfaz/prototipo_resultado.png) |

## 10. Métricas de evaluación

Cada uno de los 12 videos de estudiantes se compara con las 6 referencias del profesor (72 comparaciones).

* **Exactitud del reconocimiento:** porcentaje de estudiantes cuya referencia más parecida es su coreografía real.
* **Matriz de confusión** del reconocimiento.
* **Similitud media por tipo de comparación:** misma coreografía, otra coreografía del mismo estilo y otro estilo. Si el sistema funciona, la primera debe ser la más alta.
* **Similitud por parte del cuerpo:** brazos, piernas y tronco.

## 11. Resultados y análisis

| Métrica | Valor |
|---|---|
| Exactitud del reconocimiento | **83 %** (10 de 12) |
| Similitud media con la misma coreografía | **78,3 %** |
| Similitud media con otra coreografía del mismo estilo | 67,8 % |
| Similitud media con otro estilo | 67,4 % |

| Tipo de comparación | Brazos | Piernas | Tronco |
|---|---|---|---|
| Misma coreografía | 65,0 % | 84,9 % | 91,9 % |
| Otra coreografía, mismo estilo | 53,9 % | 71,5 % | 88,1 % |
| Otro estilo | 53,1 % | 73,4 % | 84,1 % |

La matriz completa está en [`resultados/matriz_similitud.csv`](resultados/matriz_similitud.csv).

![Evaluación](resultados/evaluacion.png)

**Alineamiento.** El bailarín d06 bailó Break ch01 con una música más rápida que el profesor. Antes de alinear, las curvas de la rodilla están desfasadas; después de DTW coinciden, y la similitud fue de 80,5 %.

![Alineamiento DTW](resultados/alineamiento_dtw.png)

**Análisis.**
* La similitud es mayor con la misma coreografía y el sistema acierta el movimiento en 10 de 12 casos.
* Los errores fueron Break ch03 (d06) y Ballet Jazz ch02 (d09), que quedaron más cerca de Break ch01.
* La diferencia entre la misma coreografía y otra (78,3 % frente a 67,8 %) no es muy grande, porque los pasos básicos comparten muchas posturas, como estar de pie con los brazos cerca del cuerpo.
* Las piernas y el tronco salen parecidos en casi todos los casos; los brazos son los que más diferencian una ejecución de otra.

## 12. Conclusiones

* El sistema compara ejecuciones de danza solo con video y señala qué parte del cuerpo corregir.
* Los ángulos hacen la comparación independiente de la posición y la estatura del bailarín, y DTW corrige las diferencias de ritmo.
* **Limitaciones:** no se contó con el dataset propio; hay una sola referencia por movimiento; la cámara es frontal y los ángulos en 2D pierden la profundidad; el valor de `E_MAX` es una decisión de diseño.
* **Trabajo futuro:** grabar el dataset propio con giro, salto y paso lateral; usar varias referencias por movimiento; entrenar una CNN para reconocer el movimiento; guardar el historial de evaluaciones del estudiante.

## Referencias

* Tsuchida, S., Fukayama, S., Hamasaki, M., & Goto, M. (2019). AIST Dance Video Database: Multi-genre, multi-dancer, and multi-camera database for dance information processing. *ISMIR 2019*.
* He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017). Mask R-CNN. *ICCV 2017*.
* Lin, T.-Y., et al. (2014). Microsoft COCO: Common objects in context. *ECCV 2014*.
* Sakoe, H., & Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing*.
