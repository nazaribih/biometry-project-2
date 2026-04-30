"""
Iris Recognition – Core Processing Module
Project 2, Biometria
Implements:
  • Iris segmentation (grade 4.0)
  • Daugman iris code + Hamming comparison (grade 5.0)
"""

import numpy as np
import cv2
from scipy.ndimage import binary_fill_holes, label as scipy_label


# ─────────────────────────────────────────────────────────────────────────────
class IrisProcessor:
    """
    Parameters
    ----------
    xi  : float   iris  binarisation divisor   (PI = P / xi)
    xp  : float   pupil binarisation divisor   (PP = P / xp)
    gabor_freq : float   Gabor wavelet frequency f  (σ = ½πf)
    """

    def __init__(self, xi: float = 1.5, xp: float = 2.5,
                 gabor_freq: float = 0.1):
        self.xi = xi
        self.xp = xp
        self.gabor_freq = gabor_freq

    # ── public entry point ────────────────────────────────────────────────────
    def process(self, img_rgb: np.ndarray) -> dict:
        """Full pipeline: segmentation → unwrap → iris code."""
        gray = self._to_gray(img_rgb)

        # Mean pixel value – base threshold (formula from spec)
        P  = float(np.mean(gray))
        PP = P / self.xp          # pupil  threshold
        PI = P / self.xi          # iris   threshold

        pupil    = self._detect_pupil(gray, PP)
        iris_bd  = self._detect_iris(gray, PI, pupil)
        unwrapped = self._unwrap_iris(gray, pupil, iris_bd)
        code      = self._generate_iris_code(unwrapped)

        return {
            "gray":      gray,
            "P": P, "PP": PP, "PI": PI,
            "pupil":     pupil,
            "iris":      iris_bd,
            "unwrapped": unwrapped,
            "iris_code": code,
        }

    def annotate(self, img_rgb: np.ndarray,
                 pupil: dict, iris_bd: dict) -> np.ndarray:
        """Draw pupil (green) and iris (red) circles on a copy of the image."""
        out = img_rgb.copy()
        cx, cy = pupil["cx"], pupil["cy"]
        cv2.circle(out, (cx, cy), pupil["radius"],  (0, 220, 0),   2)
        cv2.circle(out, (cx, cy), iris_bd["radius"], (220, 50, 50), 2)
        cv2.circle(out, (cx, cy), 4,                 (0, 220, 220), -1)
        return out

    @staticmethod
    def hamming_distance(code1: np.ndarray, code2: np.ndarray) -> float:
        """Normalised Hamming distance  d ∈ [0, 1]."""
        n = min(len(code1), len(code2))
        return float(np.sum(code1[:n] ^ code2[:n])) / n

    # ── grayscale conversion ──────────────────────────────────────────────────
    @staticmethod
    def _to_gray(img: np.ndarray) -> np.ndarray:
        if img.ndim == 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return img.copy()

    # ── pupil detection ───────────────────────────────────────────────────────
    def _detect_pupil(self, gray: np.ndarray, threshold: float) -> dict:
        t = int(np.clip(threshold, 1, 253))
        _, binary = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)

        # Morphological: close holes, then open to remove small specks
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close, iterations=3)
        binary  = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k_open,  iterations=2)
        binary  = (binary_fill_holes(binary > 0).astype(np.uint8)) * 255
        binary  = self._keep_largest_component(binary)

        cx, cy, r = self._circle_from_projections(binary)
        return {"binary": binary, "cx": cx, "cy": cy, "radius": r}

    # ── iris outer boundary detection ─────────────────────────────────────────
    def _detect_iris(self, gray: np.ndarray, threshold: float,
                     pupil: dict) -> dict:
        t = int(np.clip(threshold, 1, 253))
        _, binary = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)

        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close, iterations=4)
        binary  = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k_open,  iterations=2)
        binary  = (binary_fill_holes(binary > 0).astype(np.uint8)) * 255
        binary  = self._keep_largest_component(binary)

        cx, cy   = pupil["cx"], pupil["cy"]          # centre inherited from pupil
        r_iris   = self._iris_radius_from_contour(binary, cx, cy)
        return {"binary": binary, "cx": cx, "cy": cy, "radius": r_iris}

    # ── helper: keep only the single largest connected component ─────────────
    @staticmethod
    def _keep_largest_component(binary: np.ndarray) -> np.ndarray:
        labeled, n = scipy_label(binary > 0)
        if n == 0:
            return binary
        sizes    = np.bincount(labeled.ravel())
        sizes[0] = 0
        best     = np.argmax(sizes)
        out      = np.zeros_like(binary)
        out[labeled == best] = 255
        return out

    # ── helper: centre + radius from horizontal/vertical projections ──────────
    @staticmethod
    def _circle_from_projections(binary: np.ndarray):
        h_proj = np.sum(binary > 0, axis=0)   # column sums → find cx
        v_proj = np.sum(binary > 0, axis=1)   # row    sums → find cy

        cx = int(np.argmax(h_proj))
        cy = int(np.argmax(v_proj))

        cols = np.where(h_proj > 0)[0]
        rows = np.where(v_proj > 0)[0]
        if len(cols) > 1 and len(rows) > 1:
            r = int(((cols[-1] - cols[0]) + (rows[-1] - rows[0])) / 4)
        else:
            r = 30
        return cx, cy, max(r, 8)

    # ── helper: iris radius via outer contour distance ────────────────────────
    @staticmethod
    def _iris_radius_from_contour(binary: np.ndarray,
                                  cx: int, cy: int) -> int:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            return 80   # fallback
        contour = max(contours, key=cv2.contourArea)
        pts     = contour.reshape(-1, 2).astype(float)
        dists   = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
        return max(int(np.median(dists)), 20)

    # ── polar → rectangular iris unwrapping ──────────────────────────────────
    def _unwrap_iris(self, gray: np.ndarray,
                     pupil: dict, iris_bd: dict,
                     num_angles: int = 360,
                     num_radial: int = 64) -> np.ndarray:
        """
        Sample the iris ring in polar coordinates and lay it out as a
        (num_radial × num_angles) rectangle.
        Rows   → radial direction (inner=row 0, outer=row num_radial-1)
        Columns → angular direction (0°…360°, clockwise from right)
        """
        cx, cy  = pupil["cx"], pupil["cy"]
        r_in    = max(pupil["radius"], 5)
        r_out   = max(iris_bd["radius"], r_in + 10)
        h, w    = gray.shape

        angles  = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)
        radii   = np.linspace(r_in, r_out, num_radial)
        cos_a   = np.cos(angles)
        sin_a   = np.sin(angles)

        unwrapped = np.zeros((num_radial, num_angles), dtype=np.float32)

        for i, r in enumerate(radii):
            xs = cx + r * cos_a
            ys = cy + r * sin_a
            x0 = np.floor(xs).astype(int)
            y0 = np.floor(ys).astype(int)
            x1 = x0 + 1
            y1 = y0 + 1
            dx = xs - x0
            dy = ys - y0

            # Bilinear interpolation with bounds check
            valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
            row   = np.zeros(num_angles, dtype=np.float32)
            row[valid] = (
                gray[y0[valid], x0[valid]] * (1 - dx[valid]) * (1 - dy[valid]) +
                gray[y0[valid], x1[valid]] *      dx[valid]  * (1 - dy[valid]) +
                gray[y1[valid], x0[valid]] * (1 - dx[valid]) *      dy[valid]  +
                gray[y1[valid], x1[valid]] *      dx[valid]  *      dy[valid]
            )
            unwrapped[i] = row

        return unwrapped

    # ── Daugman iris code generation ─────────────────────────────────────────
    def _generate_iris_code(self, unwrapped: np.ndarray,
                             num_bands: int = 8,
                             num_points: int = 128) -> np.ndarray:
        """
        Produces a 2048-bit (8 × 128 × 2) iris code.

        Algorithm:
        1. Divide unwrapped iris into 8 radial bands.
        2. Apply angular mask per band (avoid eyelids/lashes).
        3. Radially average each column with a Gaussian window → 1-D signal.
        4. Resample valid angular segment to num_points=128.
        5. Apply Gabor wavelet at each of the 128 positions.
           G(x, x0, σ, f) = exp{-(x-x0)²/σ²} · exp(-i2πfx)
           σ = ½πf   (as per lecture note – NOT 1/(2πf) !)
        6. Encode real+imaginary signs as 2 bits per coefficient.
        """
        num_radial, num_angles = unwrapped.shape
        band_h = max(num_radial // num_bands, 1)

        f     = float(self.gabor_freq)
        sigma = 0.5 * np.pi * f          # σ = ½πf

        gauss_w   = self._gauss_weights(band_h)
        ang_masks = self._angle_masks(num_angles)

        bits = []

        for b in range(num_bands):
            band = unwrapped[b * band_h : (b + 1) * band_h, :]   # (band_h, num_angles)

            # ── radial averaging (Gaussian-weighted) → 1-D signal ──
            signal = (band * gauss_w[:, np.newaxis]).sum(axis=0)  # (num_angles,)

            # ── angular mask ──
            valid = np.where(ang_masks[b])[0]
            if len(valid) < 4:
                valid = np.arange(num_angles)
            seg = signal[valid]

            # ── resample masked segment to num_points ──
            idx_in  = np.linspace(0, len(seg) - 1, num_points)
            seg_rs  = np.interp(idx_in, np.arange(len(seg)), seg)

            # ── vectorised Gabor transform ──────────────────────────
            # x normalised to [0, 1] so that σ = ½πf is meaningful
            # relative to the band width, regardless of num_points.
            x   = np.linspace(0.0, 1.0, num_points)
            x0s = np.linspace(0.0, 1.0, num_points)   # wavelet centres

            sigma_safe = max(sigma, 1e-6)

            # ── CENTRE the signal (crucial for discrimination) ──────
            # Without this, pixel values are always ≥ 0, so sign(Re/Im)
            # is determined solely by the fixed Gabor oscillation pattern
            # and is the same for every iris, producing zero separation.
            seg_c = seg_rs - seg_rs.mean()

            # Gaussian envelopes: G[j, k] = exp(-(x[j] - x0s[k])² / σ²)
            diff2 = (x[:, np.newaxis] - x0s[np.newaxis, :]) ** 2
            G     = np.exp(-diff2 / sigma_safe ** 2)         # (N, N) real

            # c[k] = Σ_j seg_c(xj) · exp(-(xj-x0k)²/σ²) · exp(-i2πfxj)
            angle = 2 * np.pi * f * x
            zR    = seg_c *  np.cos(angle)   # real part of seg_c · osc
            zI    = seg_c * -np.sin(angle)   # imag part of seg_c · osc
            cR    = np.dot(zR, G)            # (N,) – np.dot avoids BLAS FP quirks
            cI    = np.dot(zI, G)            # (N,)
            c     = cR + 1j * cI             # (N,) complex

            # Encode each coefficient as 2 bits (quadrant of complex plane)
            bits.extend((c.real < 0).astype(np.uint8).tolist())
            bits.extend((c.imag < 0).astype(np.uint8).tolist())

        return np.array(bits, dtype=np.uint8)   # length = 8×128×2 = 2048

    # ── Gaussian radial-averaging window ─────────────────────────────────────
    @staticmethod
    def _gauss_weights(n: int) -> np.ndarray:
        """Normalised 1-D Gaussian window of length n, centred, σ ≈ n/4."""
        x = np.linspace(-1, 1, max(n, 1))
        w = np.exp(-2.0 * x ** 2)
        return w / w.sum()

    # ── angular masks for the 8 bands ────────────────────────────────────────
    @staticmethod
    def _angle_masks(num_angles: int) -> list:
        """
        Angular restrictions (clockwise convention):
            0°   = right   (3 o'clock)
            90°  = bottom  (6 o'clock) – below pupil
            180° = left    (9 o'clock)
            270° = top     (12 o'clock) – eyelid region

        Per spec:
          Bands 0-3 (inner): 330° – exclude 30° sector below pupil (75°–105°)
          Bands 4-5        : 226° symmetric about vertical axis,
                             centred at bottom – exclude top eyelid
          Bands 6-7 (outer): 180° – bottom half only (0°–180°)
        """
        deg   = np.linspace(0, 360, num_angles, endpoint=False)
        masks = []
        for b in range(8):
            if b < 4:
                # 330°: exclude 30° at bottom (around 90°)
                mask = ~((deg >= 75) & (deg <= 105))
            elif b < 6:
                # 226°: centred at bottom → from ~337° to 203° through 0°/90°/180°
                mask = (deg <= 203) | (deg >= 337)
            else:
                # 180°: bottom half 0°→180° (through 90° = bottom of image)
                mask = deg <= 180
            masks.append(mask)
        return masks
