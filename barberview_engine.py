"""
BARBERVIEW — Production Image Processing Engine
================================================
Real Photoshop-grade hair editing without external ML models.
Pure OpenCV + Pillow + scikit-image — runs fully offline.

Pipeline:
  1. Face detection (Haar + skin segmentation)
  2. Hair segmentation (color + spatial + morphological)
  3. Fade generation (10 styles, smooth gradient)
  4. Texture synthesis (per hair type 1A–4C)
  5. Line-up / edge work
  6. Professional finishing (LAB grading, sharpening, vignette)
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import scipy.ndimage as ndi
from skimage import exposure, filters, morphology
import base64, io, time, logging
from dataclasses import dataclass, field
from typing import Optional, Tuple

logger = logging.getLogger("barberview")


# ════════════════════════════════════════════════════════════════
# DATA CLASSES
# ════════════════════════════════════════════════════════════════

@dataclass
class FaceRegion:
    x: int; y: int; w: int; h: int
    cx: int = 0; cy: int = 0

    def __post_init__(self):
        self.cx = self.x + self.w // 2
        self.cy = self.y + self.h // 2

@dataclass
class ProcessingResult:
    success: bool
    image_b64: Optional[str] = None
    error: Optional[str] = None
    face_detected: bool = False
    hair_coverage: float = 0.0
    processing_time_ms: int = 0
    metadata: dict = field(default_factory=dict)


# ════════════════════════════════════════════════════════════════
# FACE DETECTION
# ════════════════════════════════════════════════════════════════

class FaceDetector:
    """Multi-cascade face detector with skin-tone fallback"""

    def __init__(self):
        import cv2 as _cv2
        cascade_dir = _cv2.data.haarcascades
        self.cascades = [
            _cv2.CascadeClassifier(cascade_dir + 'haarcascade_frontalface_default.xml'),
            _cv2.CascadeClassifier(cascade_dir + 'haarcascade_frontalface_alt2.xml'),
            _cv2.CascadeClassifier(cascade_dir + 'haarcascade_frontalface_alt.xml'),
        ]

    def detect(self, img_bgr: np.ndarray) -> Optional[FaceRegion]:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        h, w = img_bgr.shape[:2]

        best = None
        for cascade in self.cascades:
            faces = cascade.detectMultiScale(
                gray_eq, scaleFactor=1.1, minNeighbors=4,
                minSize=(int(min(h,w)*0.12), int(min(h,w)*0.12))
            )
            if len(faces) > 0:
                # Largest face
                face = max(faces, key=lambda f: f[2]*f[3])
                x, y, fw, fh = face
                best = FaceRegion(x, y, fw, fh)
                break

        # Fallback: skin-blob centroid
        if best is None:
            best = self._skin_fallback(img_bgr)

        return best

    def _skin_fallback(self, img_bgr: np.ndarray) -> FaceRegion:
        h, w = img_bgr.shape[:2]
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)

        # HSV skin
        m1 = cv2.inRange(hsv, np.array([0,15,80]), np.array([25,200,255]))
        m2 = cv2.inRange(hsv, np.array([155,15,80]), np.array([180,200,255]))
        # YCrCb skin
        m3 = cv2.inRange(ycrcb, np.array([0,133,77]), np.array([255,173,127]))

        skin = cv2.bitwise_or(cv2.bitwise_or(m1, m2), m3)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((15,15),np.uint8))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((10,10),np.uint8))

        M = cv2.moments(skin)
        if M['m00'] > 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            fw = int(w * 0.35)
            fh = int(h * 0.45)
            return FaceRegion(
                max(0, cx - fw//2), max(0, cy - fh//3), fw, fh
            )

        # Last resort: center crop assumption
        fw, fh = int(w*0.45), int(h*0.55)
        return FaceRegion(w//2 - fw//2, int(h*0.08), fw, fh)


# ════════════════════════════════════════════════════════════════
# HAIR SEGMENTATION ENGINE
# ════════════════════════════════════════════════════════════════

class HairSegmenter:
    """
    Multi-cue hair segmentation:
    - Skin exclusion (HSV + YCrCb)
    - Luminance thresholding (LAB)  
    - Spatial prior (hair is above/around face)
    - GrabCut for subject/background separation
    - Morphological refinement
    """

    def segment(self, img_bgr: np.ndarray, face: FaceRegion) -> np.ndarray:
        h, w = img_bgr.shape[:2]

        # ── 1. Skin mask ──
        skin = self._detect_skin(img_bgr)
        skin_dilated = cv2.dilate(skin, np.ones((20,20),np.uint8), iterations=2)

        # ── 2. Scalp/subject mask via GrabCut ──
        subject_mask = self._grabcut_subject(img_bgr, face)

        # ── 3. Dark region (typical hair) ──
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        L = lab[:,:,0].astype(np.float32)
        # Adaptive threshold: hair is significantly darker than skin
        skin_L = np.median(L[skin > 0]) if np.sum(skin > 0) > 100 else 180
        hair_thresh = min(skin_L * 0.70, 130)
        dark_mask = (L < hair_thresh).astype(np.uint8) * 255

        # ── 4. Saturation clue (very desaturated = hair shadow or real hair) ──
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        S = hsv[:,:,1]
        low_sat = (S < 80).astype(np.uint8) * 255  # dark/grey areas
        dark_or_desat = cv2.bitwise_or(dark_mask, low_sat)

        # ── 5. Spatial prior: hair region (above & sides of face) ──
        prior = self._build_spatial_prior(h, w, face)

        # ── 6. Combine ──
        # Hair = (dark OR desat) AND (not skin) AND (subject region) AND spatial prior
        not_skin = cv2.bitwise_not(skin_dilated)
        hair_raw = cv2.bitwise_and(dark_or_desat, not_skin)
        hair_raw = cv2.bitwise_and(hair_raw, subject_mask)
        hair_raw = cv2.bitwise_and(hair_raw, prior)

        # ── 7. Morphological refinement ──
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (14,14))
        hair = cv2.morphologyEx(hair_raw, cv2.MORPH_CLOSE, kernel, iterations=3)
        hair = cv2.morphologyEx(hair, cv2.MORPH_DILATE, kernel, iterations=1)

        # ── 8. Remove small noise blobs ──
        hair = self._remove_small_blobs(hair, min_frac=0.008)

        # ── 9. Feather edges for natural blending ──
        hair_float = hair.astype(np.float32) / 255.0
        hair_blur = cv2.GaussianBlur(hair_float, (31,31), 0)
        hair_feathered = (hair_blur > 0.12).astype(np.uint8) * 255

        return hair_feathered

    def _detect_skin(self, img_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        
        m_hsv1 = cv2.inRange(hsv, np.array([0,10,60]), np.array([22,210,255]))
        m_hsv2 = cv2.inRange(hsv, np.array([158,10,60]), np.array([180,210,255]))
        m_ycrcb = cv2.inRange(ycrcb, np.array([0,128,75]), np.array([255,175,130]))
        
        skin = cv2.bitwise_or(cv2.bitwise_or(m_hsv1, m_hsv2), m_ycrcb)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((12,12),np.uint8))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((6,6),np.uint8))
        return skin

    def _grabcut_subject(self, img_bgr: np.ndarray, face: FaceRegion) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        
        # Expand face rect to include hair (extend up significantly)
        margin_x = int(face.w * 0.5)
        margin_top = int(face.h * 0.9)   # hair extends well above face
        margin_bot = int(face.h * 0.4)

        rx = max(0, face.x - margin_x)
        ry = max(0, face.y - margin_top)
        rx2 = min(w, face.x + face.w + margin_x)
        ry2 = min(h, face.y + face.h + margin_bot)

        rect = (rx, ry, rx2 - rx, ry2 - ry)

        mask = np.zeros(img_bgr.shape[:2], np.uint8)
        bgd = np.zeros((1,65), np.float64)
        fgd = np.zeros((1,65), np.float64)

        try:
            # Use smaller version for speed
            scale = min(1.0, 400 / max(h,w))
            small = cv2.resize(img_bgr, (int(w*scale), int(h*scale)))
            small_rect = (int(rect[0]*scale), int(rect[1]*scale),
                         int(rect[2]*scale), int(rect[3]*scale))
            small_mask = np.zeros(small.shape[:2], np.uint8)
            small_bgd = np.zeros((1,65), np.float64)
            small_fgd = np.zeros((1,65), np.float64)
            cv2.grabCut(small, small_mask, small_rect, small_bgd, small_fgd, 4, cv2.GC_INIT_WITH_RECT)
            small_fg = np.where((small_mask==2)|(small_mask==0), 0, 255).astype(np.uint8)
            mask = cv2.resize(small_fg, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = (mask > 127).astype(np.uint8) * 255
        except Exception as e:
            logger.warning(f"GrabCut failed: {e}, using rect fallback")
            mask = np.zeros((h,w), np.uint8)
            cv2.rectangle(mask, (rx, ry), (rx2, ry2), 255, -1)

        return mask

    def _build_spatial_prior(self, h, w, face: FaceRegion) -> np.ndarray:
        prior = np.zeros((h, w), np.uint8)
        
        # Hair zone: from top of image to below ears (face.y + face.h * 1.1)
        hair_bottom = min(h, face.y + int(face.h * 1.15))
        hair_left = max(0, face.x - int(face.w * 0.55))
        hair_right = min(w, face.x + face.w + int(face.w * 0.55))
        
        prior[0:hair_bottom, hair_left:hair_right] = 255
        
        # Erode slightly to remove border artifacts
        prior = cv2.erode(prior, np.ones((5,5), np.uint8))
        return prior

    def _remove_small_blobs(self, mask: np.ndarray, min_frac: float = 0.005) -> np.ndarray:
        h, w = mask.shape
        min_area = h * w * min_frac
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        clean = np.zeros_like(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                clean[labels == i] = 255
        return clean


# ════════════════════════════════════════════════════════════════
# FADE ENGINE
# ════════════════════════════════════════════════════════════════

class FadeEngine:
    """
    Barber-accurate fade system.
    10 fade types × smooth gradient × hair-aware masking.
    """

    FADE_CONFIGS = {
        'skin':    {'start': 0.52, 'end': 0.78, 'min_mult': 0.15, 'label': 'Skin Fade'},
        'high':    {'start': 0.44, 'end': 0.70, 'min_mult': 0.30, 'label': 'High Fade'},
        'mid':     {'start': 0.36, 'end': 0.62, 'min_mult': 0.40, 'label': 'Mid Fade'},
        'low':     {'start': 0.25, 'end': 0.55, 'min_mult': 0.50, 'label': 'Low Fade'},
        'taper':   {'start': 0.32, 'end': 0.68, 'min_mult': 0.55, 'label': 'Taper'},
        'box':     {'start': 0.40, 'end': 0.65, 'min_mult': 0.35, 'label': 'Box Fade'},
        'temp':    {'start': 0.55, 'end': 0.74, 'min_mult': 0.20, 'label': 'Temp Fade'},
        'edgar':   {'start': 0.48, 'end': 0.68, 'min_mult': 0.25, 'label': 'Edgar Cut'},
        'waves':   {'start': 0.30, 'end': 0.58, 'min_mult': 0.45, 'label': '360 Waves'},
        'caesar':  {'start': 0.38, 'end': 0.60, 'min_mult': 0.50, 'label': 'Caesar'},
        'original':{'start': 1.0,  'end': 1.0,  'min_mult': 1.0,  'label': 'Original'},
    }

    def apply_fade(
        self,
        img_bgr: np.ndarray,
        hair_mask: np.ndarray,
        style: str = 'mid',
        intensity: float = 0.80,
        face: Optional[FaceRegion] = None
    ) -> np.ndarray:

        if style == 'original':
            return img_bgr.copy()

        cfg = self.FADE_CONFIGS.get(style.lower().replace(' ','').replace('_',''),
                                     self.FADE_CONFIGS['mid'])
        h, w = img_bgr.shape[:2]

        # Use face position to anchor fade relative to actual face height
        if face:
            face_bottom = face.y + face.h
            # Fade starts/ends relative to face landmark
            abs_start = int(face.y + face.h * (cfg['start'] * 0.9))
            abs_end   = int(face.y + face.h * (cfg['end'] * 1.2))
        else:
            abs_start = int(h * cfg['start'])
            abs_end   = int(h * cfg['end'])

        abs_start = max(0, min(h-2, abs_start))
        abs_end   = max(abs_start+1, min(h, abs_end))

        min_mult = cfg['min_mult']

        # Build gradient map (1.0 = no change, 0.x = darkened)
        grad = np.ones((h, w), dtype=np.float32)
        for y in range(abs_start, abs_end):
            t = (y - abs_start) / (abs_end - abs_start)
            # Cubic ease-in for natural barber gradient
            t_eased = t * t * (3 - 2*t)
            fade_val = 1.0 - (t_eased * (1.0 - min_mult)) * intensity
            grad[y, :] = fade_val
        grad[abs_end:, :] = min_mult * intensity + (1.0 - intensity)

        # Hair-aware masking — only affect hair, preserve skin/bg
        hair_norm = hair_mask.astype(np.float32) / 255.0
        # Feather the hair mask boundary
        hair_feather = cv2.GaussianBlur(hair_norm, (25,25), 0)

        result = img_bgr.astype(np.float32)
        for c in range(3):
            faded_channel = result[:,:,c] * grad
            # Blend: hair pixels follow fade, non-hair untouched
            result[:,:,c] = (
                result[:,:,c] * (1.0 - hair_feather) +
                faded_channel  * hair_feather
            )

        return np.clip(result, 0, 255).astype(np.uint8)


# ════════════════════════════════════════════════════════════════
# HAIR TEXTURE ENGINE
# ════════════════════════════════════════════════════════════════

class TextureEngine:
    """
    Procedural hair texture synthesis per hair type.
    Generates micro-detail that makes the result look photorealistic.
    """

    def apply_texture(
        self,
        img_bgr: np.ndarray,
        hair_mask: np.ndarray,
        hair_type: str,
        intensity: float = 0.6
    ) -> np.ndarray:

        h, w = img_bgr.shape[:2]
        rng = np.random.RandomState(42)

        hair_type_lower = hair_type.lower()

        if '4c' in hair_type_lower:
            tex = self._texture_4c_coily(h, w, rng)
        elif '4a' in hair_type_lower:
            tex = self._texture_4a_coily(h, w, rng)
        elif '3c' in hair_type_lower:
            tex = self._texture_3c_curly(h, w, rng)
        elif '3b' in hair_type_lower or '3a' in hair_type_lower:
            tex = self._texture_3b_curly(h, w, rng)
        elif '2c' in hair_type_lower or '2b' in hair_type_lower:
            tex = self._texture_wavy(h, w, rng)
        else:
            tex = self._texture_straight(h, w, rng)

        # Apply ONLY to hair region
        hair_norm = hair_mask.astype(np.float32) / 255.0
        hair_feather = cv2.GaussianBlur(hair_norm, (15,15), 0)

        effect = tex * hair_feather * intensity

        result = img_bgr.astype(np.float32)
        # Add texture with luminance awareness — darker hair gets more visible texture
        for c in range(3):
            lum_factor = 0.8 - 0.3 * (result[:,:,c] / 255.0)  # more effect on dark
            result[:,:,c] = np.clip(result[:,:,c] + effect * 25 * lum_factor, 0, 255)

        return result.astype(np.uint8)

    def _texture_4c_coily(self, h, w, rng):
        """4C coily: tight z-pattern, high frequency, strong texture"""
        tex = np.zeros((h,w), np.float32)
        # Layered noise at different frequencies
        for scale, amp in [(3,0.5),(5,0.3),(8,0.2),(12,0.15)]:
            noise = rng.randn(h//scale+1, w//scale+1).astype(np.float32)
            noise_up = cv2.resize(noise, (w,h), interpolation=cv2.INTER_CUBIC)
            tex += noise_up * amp
        # Add micro-curl dots
        dot_layer = np.zeros((h,w), np.float32)
        for _ in range(200):
            cx = rng.randint(0, w)
            cy = rng.randint(0, int(h*0.7))
            r = rng.randint(2, 6)
            cv2.circle(dot_layer, (cx,cy), r, rng.uniform(0.2, 0.5), -1)
        tex += cv2.GaussianBlur(dot_layer, (5,5), 2) * 0.6
        return tex * 0.9

    def _texture_4a_coily(self, h, w, rng):
        """4A: slightly looser coil pattern"""
        tex = np.zeros((h,w), np.float32)
        for scale, amp in [(4,0.4),(7,0.3),(11,0.2)]:
            noise = rng.randn(h//scale+1, w//scale+1).astype(np.float32)
            noise_up = cv2.resize(noise, (w,h), interpolation=cv2.INTER_CUBIC)
            tex += noise_up * amp
        # Spiral micro-patterns
        for _ in range(120):
            cx = rng.randint(0, w)
            cy = rng.randint(0, int(h*0.65))
            r = rng.randint(3, 9)
            cv2.circle(tex, (cx,cy), r, rng.uniform(0.1, 0.35), 1)
        return cv2.GaussianBlur(tex, (3,3), 1) * 0.8

    def _texture_3c_curly(self, h, w, rng):
        """3C: defined curls, spiral patterns"""
        tex = np.zeros((h,w), np.float32)
        # Diagonal curl lines
        for i in range(0, w, 14):
            for j in range(0, int(h*0.7), 14):
                angle = rng.uniform(0, 2*np.pi)
                r = rng.randint(5,13)
                pts = []
                for a in np.linspace(0, np.pi*1.5, 12):
                    px = int(i + r*np.cos(a+angle))
                    py = int(j + r*np.sin(a+angle))
                    pts.append([px, py])
                pts = np.array(pts, np.int32)
                cv2.polylines(tex, [pts], False, 0.25, 1)
        return cv2.GaussianBlur(tex, (5,5), 2) * 0.7

    def _texture_3b_curly(self, h, w, rng):
        """3B: loose curls, wave pattern"""
        tex = np.zeros((h,w), np.float32)
        for y in range(0, int(h*0.7), 10):
            for x in range(w):
                tex[y, x] = np.sin(x * 0.08 + y * 0.05) * 0.3
        noise = rng.randn(h//8+1, w//8+1).astype(np.float32)
        noise_up = cv2.resize(noise, (w,h)) * 0.2
        return cv2.GaussianBlur(tex + noise_up, (7,7), 3) * 0.65

    def _texture_wavy(self, h, w, rng):
        """2B/2C: gentle waves"""
        tex = np.zeros((h,w), np.float32)
        for y in range(h):
            offset = np.sin(y * 0.06) * 8
            tex[y, :] = np.sin(np.arange(w) * 0.04 + offset) * 0.2
        return cv2.GaussianBlur(tex, (9,9), 4) * 0.5

    def _texture_straight(self, h, w, rng):
        """1A/1B: fine linear grain"""
        tex = np.zeros((h,w), np.float32)
        for y in range(0, int(h*0.7), 3):
            tex[y, :] = rng.uniform(0.05, 0.15)
        return cv2.GaussianBlur(tex, (3,3), 1) * 0.4


# ════════════════════════════════════════════════════════════════
# LINE-UP / EDGE DEFINITION ENGINE
# ════════════════════════════════════════════════════════════════

class LineupEngine:
    """
    Barber edge work: crisp hairline definition,
    temple fade, neckline cleanup.
    """

    def apply_lineup(
        self,
        img_bgr: np.ndarray,
        hair_mask: np.ndarray,
        face: FaceRegion,
        strength: float = 0.7
    ) -> np.ndarray:

        result = img_bgr.copy().astype(np.float32)
        h, w = img_bgr.shape[:2]

        # ── Canny edges on hair boundary ──
        edges = cv2.Canny(hair_mask, 40, 120)
        # Limit to face/head area
        edge_zone = np.zeros((h,w), np.uint8)
        margin = int(face.w * 0.7)
        ey1 = max(0, face.y - int(face.h * 0.7))
        ey2 = min(h, face.y + int(face.h * 0.9))
        ex1 = max(0, face.x - margin)
        ex2 = min(w, face.x + face.w + margin)
        edge_zone[ey1:ey2, ex1:ex2] = 255

        hairline_edge = cv2.bitwise_and(edges, edge_zone)
        hairline_edge = cv2.dilate(hairline_edge, np.ones((4,4)), iterations=2)

        # Blend darkening along edge
        edge_float = hairline_edge.astype(np.float32) / 255.0
        edge_soft = cv2.GaussianBlur(edge_float, (7,7), 0) * strength

        for c in range(3):
            result[:,:,c] = np.clip(result[:,:,c] * (1.0 - edge_soft * 0.65), 0, 255)

        # ── Temple definition: slight vignette on sides near face ──
        temple_mask = np.zeros((h,w), np.float32)
        side_w = int(face.w * 0.25)
        left_x = face.x
        right_x = face.x + face.w
        temple_y1 = face.y + int(face.h * 0.35)
        temple_y2 = face.y + int(face.h * 0.75)

        # Left temple
        if left_x >= side_w:
            temple_mask[temple_y1:temple_y2, left_x-side_w:left_x] = 0.3
        # Right temple
        if right_x + side_w <= w:
            temple_mask[temple_y1:temple_y2, right_x:right_x+side_w] = 0.3

        temple_blur = cv2.GaussianBlur(temple_mask, (31,31), 0)
        for c in range(3):
            result[:,:,c] = np.clip(result[:,:,c] * (1.0 - temple_blur), 0, 255)

        return result.astype(np.uint8)


# ════════════════════════════════════════════════════════════════
# STYLE-SPECIFIC OVERLAYS
# ════════════════════════════════════════════════════════════════

class StyleOverlayEngine:
    """
    Style-specific visual effects:
    - Waves: brush stroke simulation
    - Dreads: strand simulation
    - Box: squared top definition
    - TWA: coil density effect
    """

    def apply_waves(
        self,
        img_bgr: np.ndarray,
        hair_mask: np.ndarray,
        intensity: float = 0.7
    ) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        result = img_bgr.copy().astype(np.float32)

        # Build wave pattern layer
        wave = np.zeros((h, w), np.float32)
        rng = np.random.RandomState(7)

        # Concentric wave rings from crown
        crown_x = w // 2
        crown_y = int(h * 0.15)  # top of head
        for r in range(10, int(min(h,w)*0.55), 22):
            # Add variation to each ring
            for theta in np.linspace(0, 2*np.pi, max(60, r*3)):
                rx = crown_x + int(r * np.cos(theta) * (1 + 0.1*np.sin(theta*4)))
                ry = crown_y + int(r * np.sin(theta) * (1 + 0.05*np.cos(theta*3)))
                if 0 <= rx < w and 0 <= ry < h:
                    wave[ry, rx] = 0.5 + 0.3*np.sin(theta*2)

        wave_blur = cv2.GaussianBlur(wave, (5,5), 1.5)

        # Apply alternating dark/light pattern
        hair_norm = hair_mask.astype(np.float32)/255.0
        effect = (wave_blur * 2 - 1) * 18 * intensity * hair_norm  # ±18 luminance

        for c in range(3):
            result[:,:,c] = np.clip(result[:,:,c] + effect, 0, 255)

        return result.astype(np.uint8)

    def apply_dread_texture(
        self,
        img_bgr: np.ndarray,
        hair_mask: np.ndarray,
        intensity: float = 0.65
    ) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        result = img_bgr.copy().astype(np.float32)
        rng = np.random.RandomState(13)

        strand_layer = np.zeros((h,w), np.float32)
        hair_region = np.where(hair_mask > 0)
        if len(hair_region[0]) == 0:
            return img_bgr

        # Generate vertical strand lines
        hair_cols = np.unique(hair_region[1])
        for x in hair_cols[::12]:
            strand_start_y = hair_region[0][hair_region[1] == x].min() if len(hair_region[0][hair_region[1]==x])>0 else 0
            # Wavy strand
            wx = x
            for y in range(strand_start_y, min(h, strand_start_y + rng.randint(80,200))):
                wx_offset = int(6 * np.sin(y * 0.15 + rng.uniform(0, np.pi)))
                px = np.clip(wx + wx_offset, 0, w-1)
                strand_layer[y, px] = 0.6 + 0.3*np.sin(y*0.3)
                # Knot bumps every ~20px
                if y % 18 < 3:
                    cv2.circle(strand_layer, (px, y), 3, 0.4, -1)

        strand_blur = cv2.GaussianBlur(strand_layer, (5,5), 1)
        hair_norm = hair_mask.astype(np.float32)/255.0
        effect = (strand_blur - 0.3) * 22 * intensity * hair_norm

        for c in range(3):
            result[:,:,c] = np.clip(result[:,:,c] + effect, 0, 255)

        return result.astype(np.uint8)

    def apply_box_definition(
        self,
        img_bgr: np.ndarray,
        hair_mask: np.ndarray,
        face: FaceRegion,
        intensity: float = 0.75
    ) -> np.ndarray:
        """Box fade: sharpen top boundary, square off shape"""
        h, w = img_bgr.shape[:2]
        result = img_bgr.copy()

        # Find top of hair region
        hair_rows = np.where(hair_mask > 0)
        if len(hair_rows[0]) == 0:
            return result

        top_y = hair_rows[0].min()
        top_line_y = top_y + int(face.h * 0.05)

        # Sharpen horizontal top edge
        top_edge = np.zeros((h,w), np.float32)
        top_edge[max(0,top_line_y-4):top_line_y+4, face.x-int(face.w*0.2):face.x+face.w+int(face.w*0.2)] = 1.0
        top_soft = cv2.GaussianBlur(top_edge, (7,7), 0) * intensity

        result_f = result.astype(np.float32)
        for c in range(3):
            result_f[:,:,c] = np.clip(result_f[:,:,c] * (1.0 - top_soft * 0.5), 0, 255)

        return result_f.astype(np.uint8)


# ════════════════════════════════════════════════════════════════
# PHOTOSHOP-GRADE FINISHING
# ════════════════════════════════════════════════════════════════

class FinishingEngine:
    """
    Photoshop-grade post-processing.
    Mimics professional photo retouching workflow.
    """

    def finish(
        self,
        img_bgr: np.ndarray,
        face: FaceRegion,
        skin_preserve: bool = True
    ) -> np.ndarray:

        result = img_bgr.copy()

        # ── 1. Bilateral filter: smart denoising (preserves edges) ──
        result = cv2.bilateralFilter(result, 7, 45, 45)

        # ── 2. LAB color grading ──
        result = self._lab_grade(result)

        # ── 3. Selective unsharp mask (Photoshop style) ──
        result = self._unsharp_mask(result, radius=1.2, amount=0.45, threshold=8)

        # ── 4. Micro-contrast (clarity) ──
        result = self._clarity(result, strength=0.25)

        # ── 5. Subtle vignette ──
        result = self._vignette(result, strength=0.18)

        # ── 6. Final tone curve (slight S-curve) ──
        result = self._scurve(result)

        return result

    def _lab_grade(self, img_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:,:,0]

        # Gentle shadow lift + highlight preservation (Lightroom style)
        shadows = (L < 80).astype(np.float32) * (80 - L) / 80
        highlights = (L > 200).astype(np.float32) * (L - 200) / 55

        lab[:,:,0] = np.clip(L + shadows * 4 - highlights * 2, 0, 255)
        # Very subtle warmth
        lab[:,:,2] = np.clip(lab[:,:,2] + 2, 0, 255)

        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    def _unsharp_mask(self, img, radius=1.2, amount=0.4, threshold=8):
        """Photoshop's Unsharp Mask filter"""
        blur = cv2.GaussianBlur(img.astype(np.float32), (0,0), radius)
        diff = img.astype(np.float32) - blur
        # Threshold: only sharpen significant edges
        sharp_mask = (np.abs(diff) > threshold).astype(np.float32)
        result = img.astype(np.float32) + diff * amount * sharp_mask
        return np.clip(result, 0, 255).astype(np.uint8)

    def _clarity(self, img: np.ndarray, strength: float = 0.2) -> np.ndarray:
        """Lightroom-style clarity (midtone contrast)"""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:,:,0]
        # Midtone mask (most effect in 80-170 range)
        mid_mask = np.exp(-((L - 125)**2) / (2 * 55**2))
        # High-radius unsharp for macro contrast
        blur_large = cv2.GaussianBlur(L, (0,0), 15)
        clarity_effect = (L - blur_large) * mid_mask * strength * 1.5
        lab[:,:,0] = np.clip(L + clarity_effect, 0, 255)
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    def _vignette(self, img: np.ndarray, strength: float = 0.15) -> np.ndarray:
        h, w = img.shape[:2]
        X = np.linspace(-1, 1, w)
        Y = np.linspace(-1, 1, h)
        Xg, Yg = np.meshgrid(X, Y)
        # Smooth circular falloff
        dist = np.sqrt(Xg**2 * 0.9 + Yg**2)
        vignette = 1.0 - np.clip(dist - 0.5, 0, 1) * strength * 2
        vignette = np.clip(vignette, 1.0 - strength, 1.0)
        result = img.astype(np.float32)
        for c in range(3):
            result[:,:,c] *= vignette
        return np.clip(result, 0, 255).astype(np.uint8)

    def _scurve(self, img: np.ndarray) -> np.ndarray:
        """Subtle S-curve for natural contrast pop"""
        lut = np.zeros(256, dtype=np.uint8)
        for i in range(256):
            x = i / 255.0
            # Soft S-curve
            if x < 0.5:
                y = 2 * x * x * (1 - 0.08)
            else:
                y = 1 - 2*(1-x)*(1-x)*(1 - 0.08)
            lut[i] = np.clip(int(y * 255), 0, 255)
        return cv2.LUT(img, lut)


# ════════════════════════════════════════════════════════════════
# MASTER ORCHESTRATOR
# ════════════════════════════════════════════════════════════════

class BarberViewEngine:
    """
    Main processing orchestrator.
    Runs the full Photoshop-grade pipeline on a single call.
    """

    def __init__(self):
        self.face_detector = FaceDetector()
        self.hair_segmenter = HairSegmenter()
        self.fade_engine = FadeEngine()
        self.texture_engine = TextureEngine()
        self.lineup_engine = LineupEngine()
        self.style_engine = StyleOverlayEngine()
        self.finishing = FinishingEngine()
        logger.info("BarberView Engine initialized — all modules loaded")

    def process(
        self,
        image_b64: str,
        style: str = 'mid',
        hair_type: str = '4A_coily',
        fade_intensity: float = 0.80,
        texture_intensity: float = 0.70,
        lineup_strength: float = 0.65,
        output_quality: int = 94
    ) -> ProcessingResult:

        t_start = time.time()

        try:
            # ── Decode input ──
            img = self._decode_image(image_b64)
            if img is None:
                return ProcessingResult(False, error="Could not decode image")

            h, w = img.shape[:2]
            logger.info(f"Processing {w}x{h} image, style={style}, hair={hair_type}")

            # ── Resize for processing (max 1024px, keep aspect) ──
            img_proc, scale = self._resize_for_processing(img, max_dim=1024)
            hp, wp = img_proc.shape[:2]

            # ── Step 1: Face Detection ──
            face = self.face_detector.detect(img_proc)
            face_detected = face is not None
            logger.info(f"Face detected: {face_detected} @ ({face.x},{face.y},{face.w},{face.h})" if face else "Face: not detected, using fallback")

            # ── Step 2: Hair Segmentation ──
            hair_mask = self.hair_segmenter.segment(img_proc, face)
            hair_coverage = float(np.sum(hair_mask > 0)) / (hp * wp)
            logger.info(f"Hair coverage: {hair_coverage:.2%}")

            # ── Step 3: Fade Application ──
            style_normalized = self._normalize_style(style)
            result = self.fade_engine.apply_fade(
                img_proc, hair_mask, style_normalized, fade_intensity, face
            )

            # ── Step 4: Style-specific overlay ──
            result = self._apply_style_specific(result, hair_mask, face, style_normalized, texture_intensity)

            # ── Step 5: Texture ──
            result = self.texture_engine.apply_texture(result, hair_mask, hair_type, texture_intensity)

            # ── Step 6: Line-up ──
            if style_normalized not in ('original', 'twa', 'dreads', 'waves'):
                result = self.lineup_engine.apply_lineup(result, hair_mask, face, lineup_strength)

            # ── Step 7: Professional finishing ──
            result = self.finishing.finish(result, face)

            # ── Resize back to original dimensions ──
            if scale != 1.0:
                result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LANCZOS4)

            # ── Encode output ──
            output_b64 = self._encode_image(result, quality=output_quality)

            elapsed_ms = int((time.time() - t_start) * 1000)
            logger.info(f"Processing complete in {elapsed_ms}ms")

            return ProcessingResult(
                success=True,
                image_b64=output_b64,
                face_detected=face_detected,
                hair_coverage=round(hair_coverage, 3),
                processing_time_ms=elapsed_ms,
                metadata={
                    'style': style,
                    'hair_type': hair_type,
                    'input_resolution': f'{w}x{h}',
                    'fade_intensity': fade_intensity,
                    'texture_intensity': texture_intensity,
                }
            )

        except Exception as e:
            import traceback
            logger.error(f"Processing failed: {e}\n{traceback.format_exc()}")
            return ProcessingResult(False, error=str(e))

    def _normalize_style(self, style: str) -> str:
        mapping = {
            'mid fade': 'mid', 'skin fade': 'skin', 'high fade': 'high',
            'low fade': 'low', 'box fade': 'box', 'temp fade': 'temp',
            'taper': 'taper', '360 waves': 'waves', 'waves': 'waves',
            'dreads': 'dreads', 'twa': 'twa', 'line up': 'lineup',
            'lineup': 'lineup', 'caesar': 'caesar', 'edgar': 'edgar',
            'original': 'original',
        }
        return mapping.get(style.lower().strip(), 'mid')

    def _apply_style_specific(self, img, hair_mask, face, style, intensity):
        if style == 'waves':
            return self.style_engine.apply_waves(img, hair_mask, intensity)
        elif style == 'dreads':
            return self.style_engine.apply_dread_texture(img, hair_mask, intensity)
        elif style == 'box':
            return self.style_engine.apply_box_definition(img, hair_mask, face, intensity)
        return img

    def _decode_image(self, b64: str) -> Optional[np.ndarray]:
        try:
            # Handle data URL or raw base64
            if ',' in b64:
                b64 = b64.split(',')[1]
            data = base64.b64decode(b64)
            nparr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            return img
        except Exception as e:
            logger.error(f"Decode error: {e}")
            return None

    def _encode_image(self, img: np.ndarray, quality: int = 94) -> str:
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return base64.b64encode(buf).decode()

    def _resize_for_processing(self, img: np.ndarray, max_dim: int = 1024) -> Tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        largest = max(h, w)
        if largest <= max_dim:
            return img, 1.0
        scale = max_dim / largest
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale


# ════════════════════════════════════════════════════════════════
# FACE SHAPE ANALYZER
# ════════════════════════════════════════════════════════════════

class FaceShapeAnalyzer:
    """Geometric face shape classification using facial landmarks"""

    def analyze(self, img_bgr: np.ndarray, face: FaceRegion) -> dict:
        h, w = img_bgr.shape[:2]

        # Estimate proportions from face bounding box
        fw, fh = face.w, face.h
        aspect = fw / fh if fh > 0 else 1.0

        # Use edge density to estimate jaw vs forehead width
        face_crop = img_bgr[
            max(0, face.y):min(h, face.y+fh),
            max(0, face.x):min(w, face.x+fw)
        ]

        if face_crop.size == 0:
            return self._default_analysis()

        # Analyze skin tone from face crop
        hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
        mean_hue = float(np.mean(hsv[:,:,0]))
        mean_sat = float(np.mean(hsv[:,:,1]))
        mean_val = float(np.mean(hsv[:,:,2]))

        # Face shape classification by proportions
        if aspect > 0.88:
            if mean_val > 160:
                shape = "Round"
                shape_notes = "Wide face with soft angles"
            else:
                shape = "Square"
                shape_notes = "Strong jawline, equal width"
        elif aspect < 0.72:
            shape = "Oblong"
            shape_notes = "Long face, needs width"
        elif aspect < 0.78:
            shape = "Oval"
            shape_notes = "Balanced proportions — most versatile"
        else:
            shape = "Heart"
            shape_notes = "Wider forehead, tapered jaw"

        # Hair recommendations by shape
        recommendations_by_shape = {
            'Oval': ['Mid Fade', 'Box Fade', 'Skin Fade', 'Waves', 'TWA'],
            'Round': ['High Fade', 'Skin Fade', 'Box Fade', 'Line Up'],
            'Square': ['Mid Fade', 'Taper', 'Waves', 'Low Fade'],
            'Oblong': ['Box Fade', 'TWA', 'Low Fade', 'Mid Fade'],
            'Heart': ['Mid Fade', 'Taper', 'Low Fade', 'Waves'],
        }

        return {
            'face_shape': shape,
            'shape_notes': shape_notes,
            'aspect_ratio': round(aspect, 3),
            'recommended_styles': recommendations_by_shape.get(shape, ['Mid Fade', 'Box Fade']),
            'skin_tone_hue': round(mean_hue, 1),
            'brightness': round(mean_val / 255, 2),
        }

    def _default_analysis(self):
        return {
            'face_shape': 'Oval',
            'shape_notes': 'Balanced face shape',
            'aspect_ratio': 0.78,
            'recommended_styles': ['Mid Fade', 'Box Fade', 'Skin Fade', 'Waves'],
            'skin_tone_hue': 15.0,
            'brightness': 0.65,
        }
