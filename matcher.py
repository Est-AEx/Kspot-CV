"""
matcher.py - Pipeline clásico: keypoints -> descriptores -> matching -> homografía.

Soporta ORB (binario, Hamming) y SIFT (flotante, L2).
"""
from dataclasses import dataclass, field
import cv2
import numpy as np


@dataclass
class Resultado:
    encontrado: bool
    H: np.ndarray | None = None
    esquinas: np.ndarray | None = None      # 4x2 en coordenadas de la escena
    n_kp_ref: int = 0
    n_kp_escena: int = 0
    n_matches_ratio: int = 0                # tras ratio test
    n_inliers: int = 0                      # tras RANSAC
    matches_inliers: list = field(default_factory=list)
    kp_escena: list = field(default_factory=list)
    mensaje: str = ""


class Detector:
    def __init__(self, metodo="orb", ratio=0.75, ransac_thresh=5.0,
                 min_matches=10, min_inliers=8, n_features=2000, cross_check=False):
        self.metodo = metodo.lower()
        self.ratio = ratio
        self.ransac_thresh = ransac_thresh
        self.min_matches = min_matches
        self.min_inliers = min_inliers
        self.cross_check = cross_check

        if self.metodo == "sift":
            self.det = cv2.SIFT_create(nfeatures=n_features)
            self.norma = cv2.NORM_L2
        elif self.metodo == "orb":
            self.det = cv2.ORB_create(nfeatures=n_features)
            self.norma = cv2.NORM_HAMMING
        else:
            raise ValueError("metodo debe ser 'orb' o 'sift'")

        # BFMatcher: Hamming para ORB, L2 para SIFT
        self.bf = cv2.BFMatcher(self.norma)
        self.bf_cc = cv2.BFMatcher(self.norma, crossCheck=True)

        self.ref_gray = None
        self.kp_ref = None
        self.des_ref = None
        self.ref_shape = None

    # ---- 1 y 2: keypoints + descriptores ----
    def _extraer(self, gray):
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)  # mejora contraste local
        return self.det.detectAndCompute(gray, None)

    def set_referencia(self, img_bgr):
        self.ref_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        self.ref_shape = self.ref_gray.shape
        self.kp_ref, self.des_ref = self._extraer(self.ref_gray)
        if self.des_ref is None or len(self.kp_ref) < 4:
            raise ValueError("La imagen de referencia tiene muy pocos keypoints.")

    # ---- 3: matching ----
    def _match(self, des_escena):
        if self.cross_check:
            m = self.bf_cc.match(self.des_ref, des_escena)
            return sorted(m, key=lambda x: x.distance)
        # kNN (k=2) + ratio test de Lowe
        knn = self.bf.knnMatch(self.des_ref, des_escena, k=2)
        buenos = []
        for par in knn:
            if len(par) == 2 and par[0].distance < self.ratio * par[1].distance:
                buenos.append(par[0])
        return buenos

    # ---- 4: homografía + RANSAC ----
    def detectar(self, escena_bgr):
        gray = cv2.cvtColor(escena_bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self._extraer(gray)
        r = Resultado(False, n_kp_ref=len(self.kp_ref),
                      n_kp_escena=len(kp) if kp else 0, kp_escena=kp or [])
        if des is None or len(kp) < 4:
            r.mensaje = "Escena sin keypoints suficientes"
            return r

        buenos = self._match(des)
        r.n_matches_ratio = len(buenos)
        if len(buenos) < self.min_matches:
            r.mensaje = f"Pocos matches ({len(buenos)} < {self.min_matches})"
            return r

        src = np.float32([self.kp_ref[m.queryIdx].pt for m in buenos]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in buenos]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_thresh)
        if H is None:
            r.mensaje = "RANSAC no encontró homografía"
            return r

        mask = mask.ravel().astype(bool)
        r.n_inliers = int(mask.sum())
        r.matches_inliers = [m for m, ok in zip(buenos, mask) if ok]
        if r.n_inliers < self.min_inliers:
            r.mensaje = f"Pocos inliers ({r.n_inliers} < {self.min_inliers})"
            return r

        h, w = self.ref_shape
        pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        esq = cv2.perspectiveTransform(pts, H).reshape(4, 2)

        if not self._plausible(esq, escena_bgr.shape):
            r.mensaje = "Homografía degenerada (cuadrilátero no convexo / absurdo)"
            return r

        r.encontrado, r.H, r.esquinas = True, H, esq
        r.mensaje = f"OK: {r.n_inliers} inliers"
        return r

    @staticmethod
    def _plausible(esq, shape):
        """Descarta homografías basura: no convexas o de área absurda."""
        c = esq.astype(np.float32).reshape(-1, 1, 2)
        if not cv2.isContourConvex(c):
            return False
        area = cv2.contourArea(c)
        area_img = shape[0] * shape[1]
        return 0.001 * area_img < area < 4 * area_img


# ---------- utilidades de dibujo ----------
def dibujar_recuadro(img, res, color=(0, 255, 0)):
    out = img.copy()
    if res.encontrado:
        cv2.polylines(out, [np.int32(res.esquinas)], True, color, 3, cv2.LINE_AA)
        txt = f"{res.n_inliers} inliers"
    else:
        txt = "No encontrado"
        color = (0, 0, 255)
    cv2.putText(out, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return out


def dibujar_matches(det, ref_bgr, escena_bgr, res):
    """Imagen lado a lado con líneas de los matches inliers."""
    return cv2.drawMatches(
        ref_bgr, det.kp_ref, escena_bgr, res.kp_escena, res.matches_inliers, None,
        matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
