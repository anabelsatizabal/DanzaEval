# Datos

Los videos no se suben a GitHub. Hay dos formas de obtenerlos:

1. **Automática (recomendada):** `python src/preparar_datos.py` descarga los 18 videos desde el sitio oficial de AIST a `data/videos_aist/`. El notebook hace lo mismo en su sección 2.
2. **Manual:** descargar los videos de la lista desde el sitio oficial de AIST (https://aistdancedb.ongaaccel.jp/, acceso público) y guardarlos en `data/videos_aist/`.

## Contenido

| Estilo | Profesor (referencia) | Estudiantes | Coreografías | Música |
|---|---|---|---|---|
| Break (gBR) | d04 | d05, d06 | ch01, ch02, ch03 | mBR0 (d04, d05), mBR2 (d06) |
| Ballet Jazz (gJB) | d07 | d08, d09 | ch01, ch02, ch03 | mJB0 (d07, d08), mJB2 (d09) |

* 18 videos MP4 de 10 a 12 s, 1920×1080, 60 fps, cámara frontal (c01), danza básica (sBM).
* Nombre de cada archivo: `estilo_sBM_cámara_bailarín_música_coreografía.mp4`, por ejemplo `gBR_sBM_c01_d04_mBR0_ch01.mp4`.
* Las músicas mBR2 y mJB2 tienen un tempo distinto, así que d06 y d09 bailan a otro ritmo que el profesor.

## Fuente y licencia

Tsuchida, S., Fukayama, S., Hamasaki, M., & Goto, M. (2019). *AIST Dance Video Database*. ISMIR 2019.
https://aistdancedb.ongaaccel.jp/ · Uso académico según los términos del sitio.
