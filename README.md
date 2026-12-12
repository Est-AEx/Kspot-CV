# Emparejamiento de imágenes con ORB/SIFT + Homografía

Dada una imagen de referencia (logo, libro, cuadro, tarjeta), el sistema la localiza
en una imagen o video y dibuja un recuadro a su alrededor, aunque esté rotada,
escalada o en perspectiva.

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
|---|---|
| `matcher.py` | Clase `Detector`: keypoints, descriptores, matching, RANSAC, validación |
| `main.py` | CLI: imagen, video, webcam, comparación ORB vs SIFT |
| `demo.py` | Datos sintéticos y experimento de robustez |

## Pipeline (4 etapas)
1. **Keypoints**: esquinas/blobs repetibles. SIFT (DoG en espacio-escala, invariante a escala y rotación) y ORB (FAST + orientación por centroide de intensidad, pirámide de escalas). Se aplica CLAHE antes para mejorar el contraste local.
2. **Descriptores**: SIFT = vector de 128 floats (histogramas de gradientes); ORB = 256 bits (BRIEF rotado, 32 bytes).
3. **Matching**: `BFMatcher` con L2 (SIFT) o Hamming (ORB). Filtros:
   - **Ratio test de Lowe** (0.75): se acepta el mejor vecino solo si es claramente mejor que el segundo.
   - **Cross-check** opcional (match mutuo).
   - **RANSAC** al estimar la homografía (umbral de reproyección 5 px) descarta los outliers restantes.
4. **Homografía**: `H` (3×3) con `cv2.findHomography`. Se proyectan las 4 esquinas de la referencia con `cv2.perspectiveTransform` y se dibuja el polígono.

### Validaciones extra (anti falsos positivos)
- Mínimo de matches (10) y de inliers (8).
- El cuadrilátero resultante debe ser **convexo** y de área razonable.
- En video: suavizado temporal exponencial de las esquinas (menos temblor).

## Resultados (datos sintéticos, `python demo.py`)
Error = distancia media de esquinas contra la verdad terreno (px). Escena 1000×700.

| Caso | ORB inliers | ORB err | SIFT inliers | SIFT err |
|---|---|---|---|---|
| Frontal | 585 | 1.65 | 201 | 0.28 |
| Rotación 45° | 198 | 3.63 | 110 | 0.47 |
| Rotación 90° | 240 | 5.29 | 105 | 0.81 |
| Escala 0.5× | 101 | 2.63 | 65 | 0.64 |
| Escala 0.3× | 18 | 32.60 | 36 | 0.49 |
| Perspectiva fuerte | 266 | 3.29 | 106 | 1.54 |

Escena de estante con 3 libros distractores: ambos métodos localizan el libro correcto (ORB 28 inliers, SIFT 30).

Video sintético (120 frames, 1000×700): **ORB ≈ 35 FPS, SIFT ≈ 8.6 FPS** (CPU, medido en este entorno; varía por equipo).

## Conclusiones
- **SIFT** es más preciso y robusto, sobre todo con escala pequeña (a 0.3× ORB casi falla: 18 inliers, 32 px de error), pero ~6× más lento.
- **ORB** es suficiente para la mayoría de casos y permite tiempo real.
- El **ratio test + RANSAC** es lo que elimina los falsos matches; sin ellos la homografía sale degenerada.
- **Limitaciones**: objetos sin textura (logos planos de un solo color), reflejos, desenfoque de movimiento, oclusión fuerte, objetos no planos.
- Los resultados son con imágenes sintéticas; para el informe final conviene añadir también pruebas con fotos reales propias.
