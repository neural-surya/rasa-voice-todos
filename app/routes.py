"""
Flask API routes for the Voice Todo App.

Endpoints
---------
POST /api/voice-command   – WAV file → STT → RASA → DB → JSON
POST /api/text-command    – plain text → RASA → DB → JSON
GET  /api/todos           – return all current todos
"""

import os
import re
import tempfile

import requests
from flask import Blueprint, jsonify, request

from .database import add_todo, clear_all_todos, get_all_todos, remove_todo
from .stt_handler import transcribe_audio

bp = Blueprint("api", __name__, url_prefix="/api")

RASA_URL = os.environ.get("RASA_URL", "http://localhost:5005")

# Set USE_FALLBACK_NLP=true to bypass RASA and use lightweight regex NLP.
# Great for smoke-testing the Flask layer independently of RASA.
USE_FALLBACK_NLP = os.environ.get("USE_FALLBACK_NLP", "false").lower() == "true"

# ---------------------------------------------------------------------------
# NLP helpers
# ---------------------------------------------------------------------------

def _call_rasa(text: str) -> dict:
    """Post *text* to the RASA /model/parse endpoint."""
    try:
        resp = requests.post(
            f"{RASA_URL}/model/parse",
            json={"text": text},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            intent = data.get("intent", {}).get("name", "unknown")
            confidence = data.get("intent", {}).get("confidence", 0.0)
            entities = {e["entity"]: e["value"] for e in data.get("entities", [])}
            return {
                "success": True,
                "intent": intent,
                "confidence": confidence,
                "entities": entities,
            }
        return {
            "success": False,
            "error": f"RASA returned HTTP {resp.status_code}: {resp.text[:200]}",
        }
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "error": (
                "Cannot connect to RASA server. "
                "Start it with: cd rasa && rasa run --enable-api\n"
                "Or set USE_FALLBACK_NLP=true to use regex NLP."
            ),
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def _fallback_nlp(text: str) -> dict:
    """
    Lightweight regex-based NLP used when RASA is not running
    (env USE_FALLBACK_NLP=true).  Lower accuracy than RASA but useful for
    quick Flask-layer testing.

    Evaluation order matters: most-specific patterns are checked first so
    that "add milk to my list" never accidentally fires list_items.
    """
    t = text.lower().strip()

    # ---------- clear_list  (check early – keywords are unambiguous) ----------
    clear_kw = (
        "clear my list", "clear the list", "clear everything", "clear it all",
        "delete everything", "delete all", "remove all",
        "empty my list", "empty the list",
        "wipe the list", "wipe everything",
        "reset the list", "start fresh", "start over",
        "nuke the list", "trash everything", "blow away",
    )
    if any(kw in t for kw in clear_kw):
        return {"success": True, "intent": "clear_list", "confidence": 0.90, "entities": {}}

    # ---------- remove_item -------------------------------------------------------
    # Explicit removal verbs that are never used for add_item
    remove_pat = re.compile(
        r"(?:remove|delete|take off|take\s+\w+\s+off|drop|cancel|cross off"
        r"|scratch off|get rid of|erase|ditch|strike off)\s+"
        r"(?:the\s+)?([a-z][a-z ]+?)(?:\s+(?:from|off|out)\b.*|$)"
    )
    m = remove_pat.search(t)
    if m:
        item = m.group(1).strip()
        if item:
            return {
                "success": True,
                "intent": "remove_item",
                "confidence": 0.85,
                "entities": {"item": item},
            }

    # ---------- add_item ----------------------------------------------------------
    add_patterns = [
        # Explicit add verbs + item + optional destination clause
        r"^(?:add|put|throw|chuck|toss|stick|slap)\s+"
        r"(?:the\s+)?([a-z][a-z ]+?)"
        r"(?:\s+(?:to|on|onto)\s+(?:my\s+)?(?:list|todo|todos|there|it)\b.*|$)",
        # "I need / buy / grab / get / don't forget / remind me"
        r"(?:^i need|^buy|^grab|^get(?! rid))\s+([a-z][a-z ]+?)(?:\s*$|,|\s+for\b)",
        r"(?:don'?t forget|remind me to get)\s+([a-z][a-z ]+?)(?:\s*$|,)",
    ]
    for pattern in add_patterns:
        m = re.search(pattern, t)
        if m:
            item = m.group(1).strip()
            # Reject items that are actually list-query words
            if item and item not in ("everything", "the list", "all"):
                return {
                    "success": True,
                    "intent": "add_item",
                    "confidence": 0.80,
                    "entities": {"item": item},
                }

    # ---------- list_items  (checked last – keywords overlap with other intents) --
    # Require an explicit query verb AND a reference to the list/todos
    list_phrases = (
        "what's on", "what is on", "whats on",
        "show me", "show todo", "show the list", "show my list",
        "display my", "display the list",
        "read out", "read my", "read the",
        "tell me what", "list everything", "list my", "list all",
        "what do i have", "what do i need to buy",
        "what have i got", "what's left",
    )
    if any(ph in t for ph in list_phrases):
        return {"success": True, "intent": "list_items", "confidence": 0.85, "entities": {}}

    return {"success": True, "intent": "unknown", "confidence": 0.0, "entities": {}}


def get_nlp_result(text: str) -> dict:
    """Route text to RASA or the fallback NLP based on configuration.
    Re-reads the env var on every call so the dashboard toggle takes effect immediately."""
    use_fallback = os.environ.get("USE_FALLBACK_NLP", "false").lower() == "true"
    if use_fallback:
        result = _fallback_nlp(text)
        result["engine"] = "fallback_regex"
        return result
    result = _call_rasa(text)
    result["engine"] = "rasa"
    return result


# ---------------------------------------------------------------------------
# Intent → Database action
# ---------------------------------------------------------------------------

def process_intent(intent: str, entities: dict) -> dict:
    """Execute the DB operation that corresponds to the recognised intent."""
    item = entities.get("item", "").strip()

    if intent == "add_item":
        if not item:
            return {"action": "error", "message": "No item specified. Try: 'add milk to my list'"}
        db_result = add_todo(item)
        if db_result["added"]:
            return {"action": "added", "item": item,
                    "message": f'Added "{item}" to your todo list.'}
        return {"action": "already_exists", "item": item,
                "message": f'"{item}" is already on your list.'}

    if intent == "remove_item":
        if not item:
            return {"action": "error", "message": "No item specified. Try: 'remove milk from my list'"}
        db_result = remove_todo(item)
        if db_result["removed"]:
            return {"action": "removed", "item": item,
                    "message": f'Removed "{item}" from your todo list.'}
        return {"action": "not_found", "item": item,
                "message": f'"{item}" was not found on your list.'}

    if intent == "list_items":
        todos = get_all_todos()
        if todos:
            joined = ", ".join(todos)
            return {"action": "listed", "items": todos,
                    "message": f"You have {len(todos)} item(s): {joined}"}
        return {"action": "listed", "items": [],
                "message": "Your todo list is empty."}

    if intent == "clear_list":
        count = clear_all_todos()
        return {"action": "cleared", "count": count,
                "message": f"Cleared {count} item(s) from your todo list."}

    return {"action": "unknown",
            "message": f"Unrecognised intent: '{intent}'. Try: add, remove, list, or clear."}


# ---------------------------------------------------------------------------
# Route handlers
# ---------------------------------------------------------------------------

@bp.route("/voice-command", methods=["POST"])
def voice_command():
    """
    Accept a .wav audio file and process it through the full pipeline:
    STT → NLP → DB → JSON response.

    Form field : audio  (multipart/form-data)
    """
    if "audio" not in request.files:
        return jsonify({"success": False,
                        "error": 'No audio file. Send a WAV as form-data field "audio".'}), 400

    audio_file = request.files["audio"]
    if not audio_file.filename:
        return jsonify({"success": False, "error": "Empty filename."}), 400

    # Save to a temporary .wav file
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd)

    try:
        audio_file.save(tmp_path)

        # ── Step 1: Speech-to-Text ──────────────────────────────────────────
        print(f"[STT] Transcribing: {audio_file.filename}")
        stt = transcribe_audio(tmp_path)
        if not stt["success"]:
            return jsonify({"success": False, "stage": "stt",
                            "error": stt["error"]}), 422

        transcript = stt["text"]
        print(f"[STT] Result: '{transcript}'")

        # ── Step 2: NLP ─────────────────────────────────────────────────────
        print(f"[NLP] Sending: '{transcript}'")
        nlp = get_nlp_result(transcript)
        if not nlp["success"]:
            return jsonify({"success": False, "stage": "nlp",
                            "transcribed_text": transcript,
                            "error": nlp["error"]}), 503

        intent, entities = nlp["intent"], nlp["entities"]
        print(f"[NLP] Intent={intent}  Entities={entities}  "
              f"Confidence={nlp['confidence']:.2f}  Engine={nlp['engine']}")

        # ── Step 3: DB action ───────────────────────────────────────────────
        result = process_intent(intent, entities)
        print(f"[DB ] Action={result['action']}  Message={result['message']}")

        return jsonify({
            "success": True,
            "transcribed_text": transcript,
            "intent": intent,
            "confidence": nlp["confidence"],
            "entities": entities,
            "nlp_engine": nlp["engine"],
            "result": result,
        })

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@bp.route("/text-command", methods=["POST"])
def text_command():
    """
    Accept plain text and process it (no STT step).
    Useful for testing NLP + DB without voice.

    JSON body: {"text": "add milk to my list"}
    """
    body = request.get_json(silent=True) or {}
    text = body.get("text", "").strip()

    if not text:
        return jsonify({"success": False,
                        "error": 'JSON body with non-empty "text" field required.'}), 400

    print(f"[TEXT] Processing: '{text}'")

    nlp = get_nlp_result(text)
    if not nlp["success"]:
        return jsonify({"success": False, "stage": "nlp",
                        "text": text, "error": nlp["error"]}), 503

    intent, entities = nlp["intent"], nlp["entities"]
    print(f"[NLP]  Intent={intent}  Entities={entities}  "
          f"Confidence={nlp['confidence']:.2f}  Engine={nlp['engine']}")

    result = process_intent(intent, entities)
    print(f"[DB ]  Action={result['action']}  Message={result['message']}")

    return jsonify({
        "success": True,
        "text": text,
        "intent": intent,
        "confidence": nlp["confidence"],
        "entities": entities,
        "nlp_engine": nlp["engine"],
        "result": result,
    })


@bp.route("/todos", methods=["GET"])
def get_todos():
    """Return all current todo items."""
    todos = get_all_todos()
    return jsonify({"success": True, "count": len(todos), "todos": todos})
