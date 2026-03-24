"""
BARBERVIEW — Flask API Server
Serves the image processing engine over HTTP.
Run: python barberview_server.py
"""

import json, base64, time, logging, sys, os
from flask import Flask, request, jsonify, send_from_directory
from flask import make_response

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger("barberview.server")

# Lazy-load the engine (heavy imports)
_engine = None
_face_analyzer = None

def get_engine():
    global _engine, _face_analyzer
    if _engine is None:
        logger.info("Initializing BarberView Engine...")
        from barberview_engine import BarberViewEngine, FaceShapeAnalyzer
        _engine = BarberViewEngine()
        _face_analyzer = FaceShapeAnalyzer()
        logger.info("Engine ready.")
    return _engine, _face_analyzer

app = Flask(__name__)

# ── CORS ──
@app.after_request
def add_cors(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response

@app.route('/options', methods=['OPTIONS'])
def options():
    return '', 204

@app.route('/<path:path>', methods=['OPTIONS'])
def options_all(path):
    return '', 204


# ════════════════════════════════════════════════════════════════
# ENDPOINTS
# ════════════════════════════════════════════════════════════════

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'version': '3.0', 'engine': 'BarberView-CV'})


@app.route('/api/process', methods=['POST'])
def process_image():
    """
    Main hair processing endpoint.
    
    Request JSON:
      image_b64     : base64 encoded JPEG/PNG (required)
      style         : fade style (default: 'mid fade')
      hair_type     : hair type string (default: '4A_coily')
      fade_intensity: 0.0–1.0 (default: 0.80)
      texture_intensity: 0.0–1.0 (default: 0.70)
      lineup_strength: 0.0–1.0 (default: 0.65)
    
    Response JSON:
      success       : bool
      image_b64     : processed image as base64 JPEG
      face_detected : bool
      hair_coverage : float
      processing_time_ms: int
      metadata      : dict
    """
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({'success': False, 'error': 'No JSON body'}), 400

        image_b64 = data.get('image_b64', '')
        if not image_b64:
            return jsonify({'success': False, 'error': 'image_b64 required'}), 400

        style         = data.get('style', 'mid fade')
        hair_type     = data.get('hair_type', '4A_coily')
        fade_int      = float(data.get('fade_intensity', 0.80))
        tex_int       = float(data.get('texture_intensity', 0.70))
        lineup_str    = float(data.get('lineup_strength', 0.65))

        engine, _ = get_engine()
        result = engine.process(
            image_b64=image_b64,
            style=style,
            hair_type=hair_type,
            fade_intensity=fade_int,
            texture_intensity=tex_int,
            lineup_strength=lineup_str,
        )

        return jsonify({
            'success': result.success,
            'image_b64': result.image_b64,
            'face_detected': result.face_detected,
            'hair_coverage': result.hair_coverage,
            'processing_time_ms': result.processing_time_ms,
            'metadata': result.metadata,
            'error': result.error,
        })

    except Exception as e:
        logger.exception("Error in /api/process")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/analyze', methods=['POST'])
def analyze_face():
    """
    Face + hair analysis endpoint.
    
    Request JSON:
      image_b64 : base64 image (required)
      hair_type : hair type (optional)
    
    Response JSON:
      face_shape, shape_notes, recommended_styles,
      hair_coverage, face_detected, skin_tone_hue
    """
    try:
        data = request.get_json(force=True)
        image_b64 = data.get('image_b64', '')
        if not image_b64:
            return jsonify({'success': False, 'error': 'image_b64 required'}), 400

        import cv2
        import numpy as np
        import base64

        # Decode
        raw = base64.b64decode(image_b64.split(',')[-1])
        nparr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({'success': False, 'error': 'Could not decode image'}), 400

        engine, analyzer = get_engine()

        # Resize for speed
        h, w = img.shape[:2]
        if max(h,w) > 800:
            scale = 800/max(h,w)
            img = cv2.resize(img, (int(w*scale), int(h*scale)))

        face = engine.face_detector.detect(img)
        hair_mask = engine.hair_segmenter.segment(img, face)
        hair_coverage = float(np.sum(hair_mask > 0)) / (img.shape[0] * img.shape[1])

        face_analysis = analyzer.analyze(img, face)
        face_analysis['hair_coverage'] = round(hair_coverage, 3)
        face_analysis['face_detected'] = True
        face_analysis['success'] = True

        return jsonify(face_analysis)

    except Exception as e:
        logger.exception("Error in /api/analyze")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/styles', methods=['GET'])
def get_styles():
    """Return all available styles"""
    from barberview_engine import FadeEngine
    styles = []
    for key, cfg in FadeEngine.FADE_CONFIGS.items():
        styles.append({
            'id': key,
            'label': cfg['label'],
            'fade_start': cfg['start'],
            'fade_end': cfg['end'],
        })
    return jsonify({'styles': styles})


@app.route('/api/feedback', methods=['POST'])
def submit_feedback():
    """Log feedback for learning system"""
    try:
        data = request.get_json(force=True)
        # In production this writes to DB
        # Here we log it
        logger.info(f"FEEDBACK: {json.dumps(data, default=str)}")
        
        points = 10
        if not data.get('accepted', True):
            points = 25  # More points for rejection with details
        if data.get('correction_image'):
            points += 15

        return jsonify({'success': True, 'points_earned': points})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ════════════════════════════════════════════════════════════════
# STARTUP
# ════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5050))
    logger.info(f"Starting BARBERVIEW server on port {port}")
    
    # Pre-warm the engine
    get_engine()
    
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
