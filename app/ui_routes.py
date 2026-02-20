"""
UI Routes
=========
Backend API for the web dashboard.  All endpoints are prefixed /ui/
(served HTML) or /api/ui/ (JSON API consumed by the dashboard JS).
"""

import io
import os
import subprocess
import tempfile
import time

import requests
from flask import Blueprint, jsonify, render_template, request, send_file

from . import process_manager as pm

ui = Blueprint("ui", __name__)

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR = os.path.join(BASE_DIR, "test_audio")

RASA_URL  = lambda: os.environ.get("RASA_URL",  "http://localhost:5005")
FLASK_URL = lambda: os.environ.get("FLASK_URL", "http://localhost:5000")


# ── Dashboard page ────────────────────────────────────────────────────────────

@ui.route("/")
def index():
    return render_template("index.html")


# ── Status ────────────────────────────────────────────────────────────────────

@ui.route("/api/ui/status")
def status():
    rasa_ok = pm.is_rasa_running()
    models   = pm.list_models()
    training = pm.get_training_state()

    return jsonify({
        "flask":        True,
        "rasa":         rasa_ok,
        "models":       models,
        "model_count":  len(models),
        "training":     training["status"],
        "rasa_url":     RASA_URL(),
        "flask_url":    FLASK_URL(),
        "fallback_nlp": os.environ.get("USE_FALLBACK_NLP", "false").lower() == "true",
    })


# ── RASA server management ────────────────────────────────────────────────────

@ui.route("/api/ui/rasa/start", methods=["POST"])
def rasa_start():
    body = request.get_json(silent=True) or {}
    mode = body.get("mode", "local")   # "local" | "docker"

    if mode == "docker":
        image = body.get("docker_image", "rasa/rasa:3.6.21-full").strip() or "rasa/rasa:3.6.21-full"
        result = pm.start_rasa_server_docker(image=image)
    else:
        venv = body.get("venv", "").strip()
        if venv:
            os.environ["RASA_VENV"] = venv
        result = pm.start_rasa_server()

    return jsonify(result), 200 if result["success"] else 500


@ui.route("/api/ui/rasa/stop", methods=["POST"])
def rasa_stop():
    result = pm.stop_rasa_server()
    return jsonify(result), 200 if result["success"] else 400


# ── Training ──────────────────────────────────────────────────────────────────

@ui.route("/api/ui/rasa/train", methods=["POST"])
def rasa_train():
    body = request.get_json(silent=True) or {}
    docker_image = body.get("docker_image", "").strip()
    result = pm.start_training(docker_image=docker_image)
    return jsonify(result), 200 if result["success"] else 400


@ui.route("/api/ui/rasa/train/log")
def train_log():
    state = pm.get_training_state()
    return jsonify(state)


@ui.route("/api/ui/nlp-mode", methods=["POST"])
def set_nlp_mode():
    body = request.get_json(silent=True) or {}
    fallback = bool(body.get("fallback", False))
    os.environ["USE_FALLBACK_NLP"] = "true" if fallback else "false"
    return jsonify({"success": True, "fallback_nlp": fallback,
                    "message": f"NLP mode set to {'Fallback Regex' if fallback else 'RASA'}"})


@ui.route("/api/ui/models")
def list_models():
    models = pm.list_models()
    return jsonify({"models": models, "count": len(models)})


# ── Audio helpers ─────────────────────────────────────────────────────────────

@ui.route("/api/ui/audio/generate", methods=["POST"])
def generate_audio():
    """Generate a WAV file from text using gTTS + afconvert (macOS)."""
    body     = request.get_json(silent=True) or {}
    text     = body.get("text", "").strip()
    filename = body.get("filename", "custom.wav").strip()

    if not text:
        return jsonify({"success": False, "error": "text is required"}), 400

    # Sanitise filename
    filename = os.path.basename(filename)
    if not filename.endswith(".wav"):
        filename += ".wav"

    try:
        from gtts import gTTS
    except ImportError:
        return jsonify({"success": False, "error": "gTTS not installed (pip install gTTS)"}), 500

    try:
        tts     = gTTS(text=text, lang="en", slow=False)
        mp3_buf = io.BytesIO()
        tts.write_to_fp(mp3_buf)

        tmp_mp3  = os.path.join(AUDIO_DIR, filename.replace(".wav", "_tmp.mp3"))
        wav_path = os.path.join(AUDIO_DIR, filename)

        with open(tmp_mp3, "wb") as f:
            f.write(mp3_buf.getvalue())

        # Convert: afconvert (macOS built-in) → ffmpeg → error
        converted = False
        result = subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", tmp_mp3, wav_path],
            capture_output=True, timeout=30,
        )
        if result.returncode == 0:
            converted = True
        else:
            result2 = subprocess.run(
                ["ffmpeg", "-y", "-i", tmp_mp3, "-ar", "16000", "-ac", "1", wav_path],
                capture_output=True, timeout=30,
            )
            if result2.returncode == 0:
                converted = True

        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)

        if not converted:
            return jsonify({"success": False,
                            "error": "Could not convert to WAV. Install ffmpeg."}), 500

        size = os.path.getsize(wav_path)
        return jsonify({"success": True, "filename": filename, "size_bytes": size})

    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@ui.route("/api/ui/audio/<filename>")
def serve_audio(filename):
    """Serve a WAV file from the test_audio directory."""
    path = os.path.join(AUDIO_DIR, os.path.basename(filename))
    if not os.path.exists(path):
        return jsonify({"error": "not found"}), 404
    return send_file(path, mimetype="audio/wav")


@ui.route("/api/ui/audio/upload", methods=["POST"])
def upload_browser_audio():
    """
    Accept raw browser audio (webm/ogg/mp4) recorded via MediaRecorder,
    convert it to WAV, and run it through the full voice pipeline.
    """
    if "audio" not in request.files:
        return jsonify({"success": False, "error": "No audio file in request"}), 400

    audio_file  = request.files["audio"]
    content_type = audio_file.content_type or "audio/webm"

    # Pick an extension based on MIME type
    ext_map = {
        "audio/webm": ".webm", "audio/ogg": ".ogg",
        "audio/mp4":  ".mp4",  "audio/wav": ".wav",
    }
    ext = ext_map.get(content_type.split(";")[0].strip(), ".webm")

    tmp_src = tempfile.mktemp(suffix=ext)
    tmp_wav = tempfile.mktemp(suffix=".wav")

    try:
        audio_file.save(tmp_src)

        if ext == ".wav":
            tmp_wav = tmp_src
        else:
            # Try afconvert, then ffmpeg
            ok = False
            for cmd in [
                ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", tmp_src, tmp_wav],
                ["ffmpeg", "-y", "-i", tmp_src, "-ar", "16000", "-ac", "1", tmp_wav],
            ]:
                r = subprocess.run(cmd, capture_output=True, timeout=30)
                if r.returncode == 0:
                    ok = True
                    break
            if not ok:
                return jsonify({"success": False,
                                "error": "Could not convert browser audio to WAV"}), 500

        # Forward the converted WAV to our own voice-command endpoint
        flask_url = FLASK_URL()
        with open(tmp_wav, "rb") as f:
            resp = requests.post(
                f"{flask_url}/api/voice-command",
                files={"audio": ("browser_recording.wav", f, "audio/wav")},
                timeout=40,
            )
        return jsonify(resp.json()), resp.status_code

    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500
    finally:
        for p in [tmp_src, tmp_wav]:
            if p and os.path.exists(p) and p != tmp_src:
                os.remove(p)
        if os.path.exists(tmp_src):
            os.remove(tmp_src)


# ── Test runners ──────────────────────────────────────────────────────────────

def _pipeline_run(test_cases: list) -> list:
    """Core logic for pipeline testing – called from the UI endpoint."""
    flask_url = FLASK_URL()

    # Reset DB
    try:
        requests.post(f"{flask_url}/api/text-command",
                      json={"text": "clear my list"}, timeout=5)
    except Exception:
        pass

    results = []
    for tc in test_cases:
        audio_path = os.path.join(AUDIO_DIR, tc.get("file", ""))
        if not os.path.exists(audio_path):
            results.append({**tc, "pass": False,
                            "error": f"File not found: {tc.get('file')}. "
                                     "Generate it using the Generate button.",
                            "elapsed": 0})
            continue

        start = time.time()
        try:
            with open(audio_path, "rb") as f:
                resp = requests.post(
                    f"{flask_url}/api/voice-command",
                    files={"audio": (tc["file"], f, "audio/wav")},
                    timeout=40,
                )
            elapsed = round(time.time() - start, 2)

            if resp.status_code != 200:
                results.append({**tc, "pass": False,
                                "error": f"HTTP {resp.status_code}: {resp.text[:200]}",
                                "elapsed": elapsed})
                continue

            data           = resp.json()
            actual_intent  = data.get("intent", "")
            actual_action  = data.get("result", {}).get("action", "")
            actual_item    = (data.get("result", {}).get("item") or "")
            stt_text       = data.get("transcribed_text", "")
            confidence     = data.get("confidence", 0)
            exp_item       = tc.get("expected_item", "")

            checks = {
                "stt_ok":       bool(stt_text),
                "intent_ok":    actual_intent == tc.get("expected_intent"),
                "action_ok":    actual_action == tc.get("expected_action"),
                "item_ok":      (not exp_item) or (exp_item.lower() in actual_item.lower()),
                "confidence_ok": confidence >= 0.3,
            }
            results.append({
                **tc,
                "pass":          all(checks.values()),
                "checks":        checks,
                "actual_intent": actual_intent,
                "actual_action": actual_action,
                "actual_item":   actual_item,
                "stt_text":      stt_text,
                "confidence":    confidence,
                "elapsed":       elapsed,
            })
        except Exception as exc:
            results.append({**tc, "pass": False, "error": str(exc),
                            "elapsed": round(time.time() - start, 2)})

    return results


def _rasa_nlu_run(test_cases: list) -> dict:
    """Core logic for RASA NLU testing."""
    rasa_url = RASA_URL()
    results  = []

    for tc in test_cases:
        try:
            resp = requests.post(f"{rasa_url}/model/parse",
                                 json={"text": tc["text"]}, timeout=10)
            if resp.status_code == 200:
                data          = resp.json()
                actual_intent = data["intent"]["name"]
                confidence    = data["intent"]["confidence"]
                entities      = {e["entity"]: e["value"] for e in data.get("entities", [])}
                actual_entity = entities.get("item", "")
                exp_entity    = tc.get("entity", "")
                intent_ok     = actual_intent == tc.get("intent")
                entity_ok     = (not exp_entity) or (exp_entity.lower() in actual_entity.lower())

                results.append({
                    **tc,
                    "pass":          intent_ok and entity_ok,
                    "actual_intent": actual_intent,
                    "actual_entity": actual_entity,
                    "confidence":    round(confidence, 3),
                    "intent_ok":     intent_ok,
                    "entity_ok":     entity_ok,
                })
            else:
                results.append({**tc, "pass": False,
                                "error": f"RASA HTTP {resp.status_code}"})
        except Exception as exc:
            results.append({**tc, "pass": False, "error": str(exc)})

    # Confusion matrix
    intents = sorted(set(tc.get("intent", "") for tc in test_cases if tc.get("intent")))
    matrix  = {e: {a: 0 for a in intents} for e in intents}
    for r in results:
        exp = r.get("intent", "")
        act = r.get("actual_intent", "")
        if exp in matrix:
            matrix[exp][act] = matrix[exp].get(act, 0) + 1

    # Per-intent accuracy
    intent_stats = {}
    for intent in intents:
        rows    = [r for r in results if r.get("intent") == intent]
        correct = sum(1 for r in rows if r.get("intent_ok"))
        intent_stats[intent] = {
            "total":    len(rows),
            "correct":  correct,
            "accuracy": round(correct / len(rows), 3) if rows else 0,
        }

    total  = len(results)
    passed = sum(1 for r in results if r.get("pass"))
    return {
        "results":      results,
        "confusion":    matrix,
        "intents":      intents,
        "intent_stats": intent_stats,
        "total":        total,
        "passed":       passed,
        "accuracy":     round(passed / total, 3) if total else 0,
    }


@ui.route("/api/ui/test/pipeline", methods=["POST"])
def run_pipeline():
    body       = request.get_json(silent=True) or {}
    test_cases = body.get("test_cases", [])
    if not test_cases:
        return jsonify({"success": False, "error": "No test cases provided"}), 400

    results = _pipeline_run(test_cases)
    passed  = sum(1 for r in results if r.get("pass"))
    return jsonify({
        "success":  True,
        "results":  results,
        "total":    len(results),
        "passed":   passed,
        "failed":   len(results) - passed,
    })


@ui.route("/api/ui/test/rasa-nlu", methods=["POST"])
def run_rasa_nlu():
    if not pm.is_rasa_running():
        return jsonify({"success": False,
                        "error": "RASA server is not running. Start it first."}), 503

    body       = request.get_json(silent=True) or {}
    test_cases = body.get("test_cases", [])
    if not test_cases:
        return jsonify({"success": False, "error": "No test cases provided"}), 400

    data = _rasa_nlu_run(test_cases)
    return jsonify({"success": True, **data})


@ui.route("/api/ui/test/compare", methods=["POST"])
def run_compare():
    body             = request.get_json(silent=True) or {}
    include_manual   = body.get("include_manual",   True)
    include_rasa     = body.get("include_rasa",     True)
    include_pipeline = body.get("include_pipeline", True)
    manual_text      = body.get("manual_text", "add milk to my list")
    rasa_cases       = body.get("rasa_cases",  [])
    pipeline_cases   = body.get("pipeline_cases", [])

    approaches = []

    # ── Approach 1: Manual ─────────────────────────────────────────────────
    if include_manual:
        flask_url = FLASK_URL()
        t0 = time.time()
        time.sleep(2.0)  # simulated human overhead
        ok = False
        try:
            r = requests.post(f"{flask_url}/api/text-command",
                              json={"text": manual_text}, timeout=15)
            ok = r.status_code == 200
        except Exception:
            pass
        elapsed = time.time() - t0
        approaches.append({
            "label":      "Manual (1 test)",
            "n_tests":    1,
            "passed":     1 if ok else 0,
            "elapsed_s":  round(elapsed, 2),
            "per_ms":     round(elapsed * 1000, 1),
            "accuracy":   100 if ok else 0,
            "note":       "Includes 2 s simulated human overhead",
        })

    # ── Approach 2: RASA text ──────────────────────────────────────────────
    if include_rasa and rasa_cases:
        if not pm.is_rasa_running():
            approaches.append({
                "label":   "RASA Text",
                "n_tests": len(rasa_cases),
                "passed":  0, "elapsed_s": 0, "per_ms": 0,
                "accuracy": 0,
                "note":    "RASA server not running – skipped",
                "skipped": True,
            })
        else:
            t0   = time.time()
            data = _rasa_nlu_run(rasa_cases)
            elapsed = time.time() - t0
            n    = data["total"]
            approaches.append({
                "label":      f"RASA Text ({n} tests)",
                "n_tests":    n,
                "passed":     data["passed"],
                "elapsed_s":  round(elapsed, 2),
                "per_ms":     round(elapsed / n * 1000, 1) if n else 0,
                "accuracy":   round(data["accuracy"] * 100, 1),
                "note":       "Pure NLP – no audio/STT",
                "detail":     data,
            })

    # ── Approach 3: Full pipeline ──────────────────────────────────────────
    if include_pipeline and pipeline_cases:
        t0      = time.time()
        results = _pipeline_run(pipeline_cases)
        elapsed = time.time() - t0
        n       = len(results)
        passed  = sum(1 for r in results if r.get("pass"))
        approaches.append({
            "label":      f"Full Pipeline ({n} files)",
            "n_tests":    n,
            "passed":     passed,
            "elapsed_s":  round(elapsed, 2),
            "per_ms":     round(elapsed / n * 1000, 1) if n else 0,
            "accuracy":   round(passed / n * 100, 1) if n else 0,
            "note":       "STT + NLP + SQLite",
            "detail":     results,
        })

    return jsonify({"success": True, "approaches": approaches})
