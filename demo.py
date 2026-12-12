"""
demo.py - Genera datos sintéticos (portada de libro + escena de estante + video)
y corre experimentos ORB vs SIFT. Sirve para probar sin tener fotos propias
y para obtener las tablas del informe.

  python demo.py
"""
import cv2
import numpy as np
from matcher import Detector, dibujar_recuadro, dibujar_matches

rng = np.random.default_rng(7)


def portada(titulo, color, w=400, h=560, seed=0):
    r = np.random.default_rng(seed)
    img = np.full((h, w, 3), color, np.uint8)
    for _ in range(25):  # formas aleatorias -> textura rica en keypoints
        c = tuple(int(x) for x in r.integers(0, 255, 3))
        p1 = (int(r.integers(0, w)), int(r.integers(0, h)))
        if r.random() < .5:
            cv2.circle(img, p1, int(r.integers(10, 60)), c, -1)
        else:
            p2 = (int(r.integers(0, w)), int(r.integers(0, h)))
            cv2.rectangle(img, p1, p2, c, -1)
    cv2.rectangle(img, (20, 20), (w - 20, 150), (255, 255, 255), -1)
    cv2.putText(img, titulo, (35, 95), cv2.FONT_HERSHEY_DUPLEX, 1.3, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(img, "VISION POR COMPUTADOR", (35, 130), cv2.FONT_HERSHEY_SIMPLEX, .6, (60, 60, 60), 2)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 0), 4)
    return img


def poner(escena, obj, esquinas):
    """Pega obj en escena con la perspectiva dada (esquinas 4x2)."""
    h, w = obj.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, np.float32(esquinas))
    warp = cv2.warpPerspective(obj, M, (escena.shape[1], escena.shape[0]))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (escena.shape[1], escena.shape[0]))
    escena[mask > 0] = warp[mask > 0]
    return escena


def fondo(w=1000, h=700):
    bg = np.full((h, w, 3), 90, np.uint8)
    noise = rng.integers(0, 40, (h, w, 3), dtype=np.uint8)
    bg = cv2.add(bg, noise)
    return cv2.GaussianBlur(bg, (3, 3), 0)


def escena_estante(ref):
    esc = fondo()
    # libros distractores
    for i, (t, col) in enumerate([("ALGEBRA", (160, 90, 50)), ("FISICA", (50, 120, 160)),
                                  ("QUIMICA", (60, 150, 80))]):
        d = portada(t, col, seed=10 + i)
        x = 20 + i * 330
        poner(esc, d, [[x, 40], [x + 300, 60], [x + 295, 450], [x, 430]])
    # libro objetivo: rotado + perspectiva, abajo a la derecha
    poner(esc, ref, [[560, 330], [900, 300], [960, 640], [600, 690]])
    return esc


def variantes(ref):
    """Escenas con distintas transformaciones para el experimento."""
    out = {}
    c = lambda a: np.float32(a)
    base = [[250, 100], [550, 100], [550, 520], [250, 520]]
    out["frontal"] = [[250, 100], [650, 100], [650, 660], [250, 660]]
    ang = {15: 15, 45: 45, 90: 90, 150: 150}
    for a in ang:
        t = np.deg2rad(a)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        pts = (np.float32([[-150, -210], [150, -210], [150, 210], [-150, 210]]) @ R.T) + [500, 350]
        out[f"rot_{a}"] = pts
    for s in (0.3, 0.5, 1.2):
        hw, hh = 200 * s, 280 * s
        out[f"escala_{s}"] = [[500 - hw, 350 - hh], [500 + hw, 350 - hh],
                              [500 + hw, 350 + hh], [500 - hw, 350 + hh]]
    out["persp_suave"] = [[300, 120], [680, 160], [640, 600], [320, 640]]
    out["persp_fuerte"] = [[300, 120], [700, 220], [620, 560], [380, 640]]
    return out


def experimento(ref):
    print("\n=== Experimento: robustez ORB vs SIFT ===")
    print(f"{'caso':14}{'método':7}{'matches':>9}{'inliers':>9}{'ok':>5}{'IoU/err px':>12}")
    filas = []
    for nombre, esq in variantes(ref).items():
        esc = poner(fondo(), ref, esq)
        for m in ("orb", "sift"):
            det = Detector(m); det.set_referencia(ref)
            r = det.detectar(esc)
            err = float("nan")
            if r.encontrado:  # error medio de esquinas vs verdad terreno
                err = float(np.mean(np.linalg.norm(r.esquinas - np.float32(esq), axis=1)))
            print(f"{nombre:14}{m.upper():7}{r.n_matches_ratio:9}{r.n_inliers:9}"
                  f"{'sí' if r.encontrado else 'no':>5}{err:12.2f}")
            filas.append((nombre, m, r.n_matches_ratio, r.n_inliers, r.encontrado, err))
    return filas


def generar_video(ref, path="demo_video.mp4", n=120):
    w, h = 1000, 700
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for i in range(n):
        t = i / n
        ang = np.deg2rad(40 * np.sin(2 * np.pi * t))
        s = 0.7 + 0.3 * np.sin(2 * np.pi * t * 1.5)
        cx, cy = 500 + 200 * np.sin(2 * np.pi * t), 350 + 80 * np.cos(2 * np.pi * t)
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        pts = (np.float32([[-150, -210], [150, -210], [150, 210], [-150, 210]]) * s) @ R.T
        pts = pts + [cx, cy]
        pts[:, 0] += pts[:, 1] * 0.0 + 25 * np.sin(2 * np.pi * t) * np.array([1, -1, -1, 1])  # perspectiva
        vw.write(poner(fondo(w, h), ref, pts))
    vw.release()


if __name__ == "__main__":
    ref = portada("PORTADA", (40, 90, 170), seed=3)
    cv2.imwrite("referencia.jpg", ref)
    esc = escena_estante(ref)
    cv2.imwrite("escena_estante.jpg", esc)
    generar_video(ref)
    print("Generados: referencia.jpg, escena_estante.jpg, demo_video.mp4")

    for m in ("orb", "sift"):
        det = Detector(m); det.set_referencia(ref)
        r = det.detectar(esc)
        print(f"[{m.upper()}] {r.mensaje}  (matches={r.n_matches_ratio})")
        cv2.imwrite(f"resultado_{m}.jpg", dibujar_recuadro(esc, r))
        if r.encontrado:
            cv2.imwrite(f"matches_{m}.jpg", dibujar_matches(det, ref, esc, r))

    experimento(ref)
