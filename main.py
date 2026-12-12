"""
main.py - Uso:
  Imagen : python main.py --ref ref.jpg --escena estante.jpg --metodo sift
  Video  : python main.py --ref ref.jpg --video video.mp4 --metodo orb --salida out.mp4
  Webcam : python main.py --ref ref.jpg --webcam
  Compara: python main.py --ref ref.jpg --escena estante.jpg --comparar
"""
import argparse
import time
import cv2
import numpy as np
from matcher import Detector, dibujar_recuadro, dibujar_matches


def leer(path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"No se pudo leer la imagen: {path}")
    return img


def modo_imagen(a):
    ref, esc = leer(a.ref), leer(a.escena)
    det = Detector(a.metodo, ratio=a.ratio, ransac_thresh=a.ransac)
    det.set_referencia(ref)
    t = time.perf_counter()
    res = det.detectar(esc)
    dt = (time.perf_counter() - t) * 1000
    print(f"[{a.metodo.upper()}] kp_ref={res.n_kp_ref} kp_escena={res.n_kp_escena} "
          f"matches(ratio)={res.n_matches_ratio} inliers={res.n_inliers} "
          f"tiempo={dt:.1f} ms -> {res.mensaje}")
    cv2.imwrite(f"resultado_{a.metodo}.jpg", dibujar_recuadro(esc, res))
    if res.encontrado:
        cv2.imwrite(f"matches_{a.metodo}.jpg", dibujar_matches(det, ref, esc, res))
        print("H =\n", np.round(res.H, 4))
    if a.mostrar:
        cv2.imshow("Resultado", dibujar_recuadro(esc, res)); cv2.waitKey(0)


def modo_comparar(a):
    ref, esc = leer(a.ref), leer(a.escena)
    print(f"{'Método':8}{'kp_esc':>8}{'matches':>9}{'inliers':>9}{'ms':>9}  encontrado")
    for m in ("orb", "sift"):
        det = Detector(m, ratio=a.ratio, ransac_thresh=a.ransac)
        det.set_referencia(ref)
        t = time.perf_counter()
        r = det.detectar(esc)
        dt = (time.perf_counter() - t) * 1000
        print(f"{m.upper():8}{r.n_kp_escena:8}{r.n_matches_ratio:9}{r.n_inliers:9}{dt:9.1f}  {r.encontrado}")
        cv2.imwrite(f"resultado_{m}.jpg", dibujar_recuadro(esc, r))
        if r.encontrado:
            cv2.imwrite(f"matches_{m}.jpg", dibujar_matches(det, ref, esc, r))


def modo_video(a):
    ref = leer(a.ref)
    cap = cv2.VideoCapture(0 if a.webcam else a.video)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la fuente de video.")
    det = Detector(a.metodo, ratio=a.ratio, ransac_thresh=a.ransac)
    det.set_referencia(ref)

    out = None
    if a.salida:
        w, h = int(cap.get(3)), int(cap.get(4))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        out = cv2.VideoWriter(a.salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    suave, n, t0 = None, 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = det.detectar(frame)
        # suavizado temporal de las esquinas (reduce temblor)
        if res.encontrado:
            suave = res.esquinas if suave is None else 0.6 * suave + 0.4 * res.esquinas
            res.esquinas = suave
        else:
            suave = None
        vis = dibujar_recuadro(frame, res)
        n += 1
        fps_real = n / (time.perf_counter() - t0)
        cv2.putText(vis, f"{a.metodo.upper()} {fps_real:.1f} FPS", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        if out:
            out.write(vis)
        if a.mostrar or a.webcam:
            cv2.imshow("Matching (q para salir)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if out:
        out.release()
    print(f"{n} frames procesados, {n / (time.perf_counter() - t0):.1f} FPS promedio")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--escena")
    p.add_argument("--video")
    p.add_argument("--webcam", action="store_true")
    p.add_argument("--metodo", choices=["orb", "sift"], default="orb")
    p.add_argument("--ratio", type=float, default=0.75)
    p.add_argument("--ransac", type=float, default=5.0)
    p.add_argument("--salida")
    p.add_argument("--mostrar", action="store_true")
    p.add_argument("--comparar", action="store_true")
    a = p.parse_args()

    if a.video or a.webcam:
        modo_video(a)
    elif a.escena and a.comparar:
        modo_comparar(a)
    elif a.escena:
        modo_imagen(a)
    else:
        p.error("Indica --escena, --video o --webcam")
