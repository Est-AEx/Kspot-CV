# Emparejamiento de imágenes con ORB/SIFT + Homografía

Dada una imagen de referencia (logo, libro, cuadro, tarjeta), el sistema la localiza en una imagen o video y dibuja un recuadro a su alrededor, aunque esté rotada, escalada o en perspectiva.

## Instalación y uso

```bash
pip install -r requirements.txt
python demo.py                                   # genera datos sintéticos + experimentos
python main.py --ref ref.jpg --escena foto.jpg --metodo sift
python main.py --ref ref.jpg --escena foto.jpg --comparar   # ORB vs SIFT
python main.py --ref ref.jpg --video v.mp4 --metodo orb --salida out.mp4
python main.py --ref ref.jpg --webcam            # tiempo real (q para salir)
```

Salidas: `resultado_<metodo>.jpg` (recuadro) y `matches_<metodo>.jpg` (líneas de matches inliers).

## Estructura

| Archivo | Función |
| --- | --- |
| `matcher.py` | Clase `Detector`: keypoints, descriptores, matching, RANSAC, validación |
| `main.py` | CLI: imagen, video, webcam, comparación ORB vs SIFT |
| `demo.py` | Datos sintéticos y experimento de robustez |

## Pipeline (4 etapas)

1. **Keypoints**: esquinas/blobs repetibles. SIFT (DoG en espacio-escala, invariante a escala y rotación) y ORB (FAST + orientación por centroide de intensidad, pirámide de escalas). Se aplica CLAHE antes para mejorar el contraste local.
2. **Descriptores**: SIFT = vector de $128$ floats (histogramas de gradientes); ORB = $256$ bits (BRIEF rotado, $32$ bytes).
3. **Matching**: `BFMatcher` con L2 (SIFT) o Hamming (ORB). Filtros:
   * **Ratio test de Lowe** ($0.75$ por defecto): se acepta el mejor vecino solo si es claramente mejor que el segundo.
   * **Cross-check** opcional (match mutuo).
   * **RANSAC** al estimar la homografía (umbral de reproyección $5\text{ px}$) descarta los outliers restantes.
4. **Homografía**: $H$ ($3\times 3$) con `cv2.findHomography`. Se proyectan las $4$ esquinas de la referencia con `cv2.perspectiveTransform` y se dibuja el polígono.

### Validaciones extra (anti falsos positivos)

* Mínimo de matches ($10$) y de inliers ($8$).
* El cuadrilátero resultante debe ser **convexo** y de área razonable.
* En video: suavizado temporal exponencial de las esquinas (menos temblor).

## Resultados con datos reales

### 1. Comparación en imagen real (`ratio = 0.75`)

En la evaluación sobre imagen real (2000 keypoints en referencia; 2000 en escena con ORB y 2001 con SIFT), ambos métodos localizan correctamente el objeto:

| Método | KP escena | Matches (ratio) | Inliers | Tiempo (ms) | Encontrado |
| --- | ---: | ---: | ---: | ---: | :---: |
| ORB | 2000 | 66 | 18 | 145.8 | True |
| SIFT | 2001 | 89 | 26 | 1246.3 | True |

Matrices de homografía obtenidas:

* **ORB** ($145.8\text{ ms}$, $18$ inliers):

  $$
  H_{\text{ORB}} = \begin{bmatrix} 1.3433 & -0.4059 & 4027.8923 \\ 0.5887 & 1.3702 & 1030.7499 \\ 0 & 0 & 1 \end{bmatrix}
  $$
* **SIFT** ($1246.3\text{ ms}$, $26$ inliers):

  $$
  H_{\text{SIFT}} = \begin{bmatrix} 1.3559 & -0.5031 & 4039.8177 \\ 0.5922 & 1.3376 & 1033.2257 \\ 0 & 0 & 1 \end{bmatrix}
  $$

### 2. Sensibilidad al umbral del ratio test de Lowe

Prueba variando el umbral `ratio` en la imagen real:

| Método | ratio | Matches | Inliers | % inliers | Encontrado |
| --- | ---: | ---: | ---: | ---: | :---: |
| ORB | 0.50 | 9 | 0 | 0.0% | False |
| ORB | 0.60 | 17 | 5 | 29.4% | False |
| ORB | 0.75 | 66 | 18 | 27.3% | True |
| ORB | 0.90 | 416 | 39 | 9.4% | True |
| SIFT | 0.50 | 8 | 0 | 0.0% | False |
| SIFT | 0.60 | 20 | 9 | 45.0% | True |
| SIFT | 0.75 | 89 | 26 | 29.2% | True |
| SIFT | 0.90 | 476 | 30 | 6.3% | False |

Se observa el compromiso típico del ratio test: valores muy bajos (`0.50`) filtran en exceso y dejan sin matches válidos (`0` inliers); `0.75` ofrece un balance sólido en ambos métodos, mientras que `0.90` dispara los matches totales pero reduce drásticamente la proporción de inliers (`9.4%` en ORB y `6.3%` en SIFT, llegando a `False` en SIFT).

### 3. Evaluación en video real (982 frames)

| Método | Frames | Detectado en | % frames | FPS |
| --- | ---: | ---: | ---: | ---: |
| ORB | 982 | 763 | 77.7% | 34.7 |
| SIFT | 982 | 574 | 58.5% | 15.2 |

## Resultados de referencia (datos sintéticos, `python demo.py`)

Error = distancia media de esquinas contra la verdad terreno ($\text{px}$). Escena $1000\times 700$.

| Caso | ORB inliers | ORB err | SIFT inliers | SIFT err |
| --- | ---: | ---: | ---: | ---: |
| Frontal | 585 | 1.65 | 201 | 0.28 |
| Rotación 45° | 198 | 3.63 | 110 | 0.47 |
| Rotación 90° | 240 | 5.29 | 105 | 0.81 |
| Escala 0.5× | 101 | 2.63 | 65 | 0.64 |
| Escala 0.3× | 18 | 32.60 | 36 | 0.49 |
| Perspectiva fuerte | 266 | 3.29 | 106 | 1.54 |

Escena de estante con $3$ libros distractores: ambos métodos localizan el libro correcto (ORB $28$ inliers, SIFT $30$).

Video sintético ($120$ frames, $1000\times 700$): **ORB $\approx 35\text{ FPS}$, SIFT $\approx 8.6\text{ FPS}$** (CPU, medido en este entorno; varía por equipo).

## Conclusiones

* **SIFT** obtiene más inliers en la imagen real ($26$ vs. $18$ con `ratio = 0.75`) y matrices de homografía consistentes, pero tarda \~8.5× más en este caso ($1246.3\text{ ms}$ vs. $145.8\text{ ms}$).
* **ORB** es mucho más rápido ($145.8\text{ ms}$ en imagen y $34.7\text{ FPS}$ en $982$ frames de video), logrando detección en el $77.7\%$ de los frames frente al $58.5\%$ de SIFT ($15.2\text{ FPS}$).
* El **ratio test + RANSAC** es clave para evitar falsos matches; ajustar el umbral permite equilibrar cobertura y pureza de inliers según la escena.
* **Limitaciones**: objetos sin textura (logos planos de un solo color), reflejos, desenfoque de movimiento, oclusión fuerte, objetos no planos.