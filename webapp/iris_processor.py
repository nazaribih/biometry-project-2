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

    def __init__(self, xi: float = 1.9, xp: float = 4.5,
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

    # ── pupil detection (Hough + threshold fallback) ─────────────────────────
    def _detect_pupil(self, gray: np.ndarray, threshold: float) -> dict:
        """
        Two-stage pupil detection:
          1. Hough circle transform on a darkness-masked image — finds an
             actual circle, not a centroid of a possibly-irregular blob.
          2. If Hough returns nothing usable, fall back to threshold +
             morphology + centroid (the original method).
        """
        h, w = gray.shape
        max_r = int(min(h, w) * 0.18)
        min_r = max(8, int(min(h, w) * 0.04))

        # ── Hough attempt ──────────────────────────────────────────────────
        # Pre-darken everything except the darkest regions so Hough only
        # sees pupil-candidate edges (kills competing circles around the iris).
        t = int(np.clip(threshold, 1, 253))
        masked = gray.copy()
        masked[gray > t] = 255
        blurred = cv2.GaussianBlur(masked, (7, 7), 1.5)

        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT,
            dp=1.0, minDist=max(min_r * 4, 80),
            param1=50, param2=15,
            minRadius=min_r, maxRadius=max_r,
        )

        cx = cy = r = None
        if circles is not None and len(circles[0]) > 0:
            # Pick the candidate with the darkest interior — that's the pupil
            best_dark = 255.0
            for c in circles[0]:
                ccx, ccy, cr = int(c[0]), int(c[1]), int(c[2])
                if (ccx - cr < 0 or ccy - cr < 0
                    or ccx + cr >= w or ccy + cr >= h):
                    continue
                mask = np.zeros_like(gray, dtype=np.uint8)
                cv2.circle(mask, (ccx, ccy), cr, 255, -1)
                d = float(gray[mask > 0].mean())
                if d < best_dark:
                    best_dark = d
                    cx, cy, r = ccx, ccy, cr
            # Only accept if interior is actually dark (pupil-like)
            if best_dark > 90:
                cx = cy = r = None

        # ── build a binary mask for visualisation/debug ────────────────────
        binary = np.zeros_like(gray, dtype=np.uint8)

        # ── Fallback: threshold + morphology + centroid ────────────────────
        if cx is None:
            _, binary = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close, iterations=2)
            binary  = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k_open,  iterations=2)
            binary  = (binary_fill_holes(binary > 0).astype(np.uint8)) * 255
            binary  = self._keep_largest_component(binary)
            cx, cy, r = self._circle_from_mask(binary)
        else:
            cv2.circle(binary, (cx, cy), r, 255, -1)

        r = int(min(max(r, min_r), max_r))
        return {"binary": binary, "cx": cx, "cy": cy, "radius": r}

    # ── iris outer boundary detection (Hough around pupil centre) ─────────
    def _detect_iris(self, gray: np.ndarray, threshold: float,
                     pupil: dict) -> dict:
        """
        Iris detection using Hough circles searched around the pupil centre.
        If Hough fails, falls back to threshold-based contour radius.
        """
        h, w = gray.shape
        cx_p, cy_p = pupil["cx"], pupil["cy"]
        r_p = pupil["radius"]

        min_r = max(int(r_p * 1.6), r_p + 12)
        max_r = int(min(h, w) * 0.40)

        # ── Hough attempt: edges in a wide band around the pupil ──────────
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT,
            dp=1.0, minDist=max(min_r, 60),
            param1=70, param2=20,
            minRadius=min_r, maxRadius=max_r,
        )

        cx, cy, r_iris = cx_p, cy_p, None
        if circles is not None and len(circles[0]) > 0:
            # Pick the circle whose centre is closest to the pupil centre
            best_d = float('inf')
            for c in circles[0]:
                ccx, ccy, cr = int(c[0]), int(c[1]), int(c[2])
                dist = ((ccx - cx_p) ** 2 + (ccy - cy_p) ** 2) ** 0.5
                if dist > r_p * 0.6:   # iris must be roughly co-centric with pupil
                    continue
                if dist < best_d:
                    best_d = dist
                    r_iris = cr        # keep the pupil's centre as the shared centre

        # ── build binary mask for debug view ──────────────────────────────
        binary = np.zeros_like(gray, dtype=np.uint8)

        # ── Fallback: threshold + morphology + contour ────────────────────
        if r_iris is None:
            t = int(np.clip(threshold, 1, 253))
            _, binary = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close, iterations=4)
            binary  = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k_open,  iterations=2)
            binary  = (binary_fill_holes(binary > 0).astype(np.uint8)) * 255
            binary  = self._keep_largest_component(binary)
            r_iris  = self._iris_radius_from_contour(binary, cx, cy)
        else:
            cv2.circle(binary, (cx, cy), r_iris, 255, -1)

        # Sanity caps: iris must be larger than pupil by a margin
        r_iris = int(min(max(r_iris, r_p + 12), max_r))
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

    # ── helper: centre + radius from binary mask (centroid-based) ────────────
    @staticmethod
    def _circle_from_mask(binary: np.ndarray):
        """
        More robust than argmax-of-projections:
        - Centre  = centroid of all white pixels  (mean x, mean y)
        - Radius  = 80th-percentile distance from centroid to white pixels
          (slightly conservative – avoids outlier bright specks inflating r)
        """
        ys, xs = np.where(binary > 0)
        if len(xs) < 4:
            h, w = binary.shape
            return w // 2, h // 2, 30

        cx = int(np.mean(xs))
        cy = int(np.mean(ys))

        dists = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        r = int(np.percentile(dists, 80))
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
        # 43rd percentile: eyelashes/lids push the outer contour upward,
        # inflating the radius — going below median gives a more accurate
        # estimate of where the actual iris boundary sits.
        return max(int(np.percentile(dists, 43)), 20)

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
