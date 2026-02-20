#!/usr/bin/env python3
"""
Full Pipeline Integration Test
===============================
Tests the complete flow for each audio file:

    .wav file → Flask /api/voice-command → STT → RASA NLP → SQLite DB → JSON

Prerequisites
-------------
1. Flask app running  :  python app.py   (port 5000)
2. RASA server running:  cd rasa && rasa run --enable-api   (port 5005)
   OR start Flask with   USE_FALLBACK_NLP=true python app.py  to skip RASA
3. Audio files present:  python test_audio/generate_audio.py

Usage
-----
    python tests/test_full_pipeline.py
    FLASK_URL=http://localhost:5000 python tests/test_full_pipeline.py
"""

import json
import os
import sys
import time
from datetime import datetime

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FLASK_URL   = os.environ.get("FLASK_URL",  "http://localhost:5000")
AUDIO_DIR   = os.path.join(os.path.dirname(os.path.dirname(__file__)), "test_audio")

# ---------------------------------------------------------------------------
# Test cases – one per audio file
# ---------------------------------------------------------------------------
TEST_CASES = [
    {
        "file":            "add_milk.wav",
        "description":     "Standard: Add milk via voice",
        "expected_intent": "add_item",
        "expected_action": "added",
        "expected_item":   "milk",
        "text_hint":       "add milk to my list",   # what gTTS said
    },
    {
        "file":            "add_eggs.wav",
        "description":     "Standard: Add eggs via voice",
        "expected_intent": "add_item",
        "expected_action": "added",
        "expected_item":   "eggs",
        "text_hint":       "put eggs on the todo",
    },
    {
        "file":            "remove_milk.wav",
        "description":     "Standard: Remove milk via voice (must add it first)",
        "expected_intent": "remove_item",
        "expected_action": "removed",
        "expected_item":   "milk",
        "text_hint":       "remove milk from the list",
        # milk is added by test 1 (add_milk.wav) — no pre-seeding needed
    },
    {
        "file":            "list_items.wav",
        "description":     "Standard: List all items",
        "expected_intent": "list_items",
        "expected_action": "listed",
        "expected_item":   None,
        "text_hint":       "what's on my list",
    },
    {
        "file":            "edge_case.wav",
        "description":     "Edge case: Informal 'throw bananas on the list'",
        "expected_intent": "add_item",
        "expected_action": "added",
        "expected_item":   "bananas",
        "text_hint":       "throw bananas on the list",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check_flask(url: str) -> bool:
    try:
        r = requests.get(f"{url}/api/todos", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def send_text_command(url: str, text: str) -> dict | None:
    try:
        r = requests.post(f"{url}/api/text-command", json={"text": text}, timeout=15)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def get_todos(url: str) -> list:
    try:
        r = requests.get(f"{url}/api/todos", timeout=5)
        return r.json().get("todos", []) if r.status_code == 200 else []
    except Exception:
        return []


def clear_todos(url: str) -> bool:
    result = send_text_command(url, "clear my list")
    return result is not None


def add_item_via_text(url: str, item: str) -> bool:
    """Pre-condition helper: add an item using the text endpoint."""
    result = send_text_command(url, f"add {item} to my list")
    return result is not None and result.get("result", {}).get("action") in ("added", "already_exists")


def send_voice_file(url: str, file_path: str) -> dict:
    """POST a WAV file to /api/voice-command and return the parsed response."""
    start = time.time()
    try:
        with open(file_path, "rb") as f:
            filename = os.path.basename(file_path)
            r = requests.post(
                f"{url}/api/voice-command",
                files={"audio": (filename, f, "audio/wav")},
                timeout=40,
            )
        elapsed = time.time() - start

        if r.status_code == 200:
            return {"ok": True, "data": r.json(), "elapsed": elapsed,
                    "http_status": r.status_code}
        return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:300]}",
                "elapsed": elapsed, "http_status": r.status_code}

    except FileNotFoundError:
        return {"ok": False, "error": f"Audio file not found: {file_path}",
                "elapsed": 0.0}
    except requests.exceptions.Timeout:
        return {"ok": False, "error": "Request timed out (>40 s) – STT may be slow",
                "elapsed": 40.0}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "elapsed": time.time() - start}


def validate_response(data: dict, test_case: dict) -> dict:
    """
    Run all validation checks against the Flask JSON response.

    Returns a dict of {check_name: bool}.
    """
    result = data.get("result", {})
    checks = {
        "stt_produced_text":    bool(data.get("transcribed_text")),
        "intent_correct":       data.get("intent") == test_case["expected_intent"],
        "action_correct":       result.get("action") == test_case["expected_action"],
        "item_in_response":     True,   # may be overridden below
        "confidence_above_0.3": data.get("confidence", 0) >= 0.30,
    }
    if test_case["expected_item"]:
        actual_item = result.get("item", "") or ""
        checks["item_in_response"] = test_case["expected_item"].lower() in actual_item.lower()
    return checks


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_integration_tests() -> list:
    print("=" * 70)
    print("  FULL PIPELINE INTEGRATION TEST")
    print(f"  Flask URL  : {FLASK_URL}")
    print(f"  Audio dir  : {AUDIO_DIR}")
    print(f"  Test cases : {len(TEST_CASES)}")
    print(f"  Started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    if not check_flask(FLASK_URL):
        print("\n  ERROR: Flask server is not reachable.")
        print("  Start it with:   python app.py")
        print("  (RASA-free mode: USE_FALLBACK_NLP=true python app.py)")
        sys.exit(1)

    # ── Pre-test: clear the database ──────────────────────────────────────
    # Tests run in order:  add_milk(1) → add_eggs(2) → remove_milk(3) → ...
    # Test 1 naturally adds milk, so test 3 can remove it. No pre-seeding needed.
    print("\n  [setup] Clearing database …")
    clear_todos(FLASK_URL)
    print("  [setup] Database cleared – running tests in dependency order")

    # ── Run each test ─────────────────────────────────────────────────────
    results = []
    total_start = time.time()

    for idx, tc in enumerate(TEST_CASES, 1):
        file_path = os.path.join(AUDIO_DIR, tc["file"])

        print(f"\n  ── [{idx}/{len(TEST_CASES)}] {tc['description']}")
        print(f"      File : {tc['file']}")
        print(f"      Hint : '{tc['text_hint']}'")

        resp = send_voice_file(FLASK_URL, file_path)

        if not resp["ok"]:
            print(f"      ERROR: {resp['error']}")
            results.append({"test": tc, "pass": False, "error": resp["error"],
                            "elapsed": resp["elapsed"]})
            continue

        data   = resp["data"]
        checks = validate_response(data, tc)
        passed = all(checks.values())

        # ── Print per-test detail ─────────────────────────────────────────
        print(f"      Status     : {'PASS ✓' if passed else 'FAIL ✗'}  ({resp['elapsed']:.2f}s)")
        print(f"      STT text   : '{data.get('transcribed_text', 'N/A')}'")
        print(f"      Intent     : {data.get('intent', 'N/A')}  "
              f"(conf {data.get('confidence', 0):.2f})")
        print(f"      Action     : {data.get('result', {}).get('action', 'N/A')}")
        print(f"      Message    : {data.get('result', {}).get('message', 'N/A')}")

        if not passed:
            bad = [k for k, v in checks.items() if not v]
            print(f"      Failed checks: {bad}")
            print(f"      Raw response : {json.dumps(data, indent=8)}")

        results.append({"test": tc, "pass": passed, "checks": checks,
                        "data": data, "elapsed": resp["elapsed"]})

    total_elapsed = time.time() - total_start

    # ── Final database state ───────────────────────────────────────────────
    todos = get_todos(FLASK_URL)
    print(f"\n  [teardown] Final todos in DB: {todos}")

    # ── Summary ────────────────────────────────────────────────────────────
    n_pass = sum(1 for r in results if r["pass"])
    n_fail = len(results) - n_pass

    print("\n" + "=" * 70)
    print("  INTEGRATION TEST SUMMARY")
    print("=" * 70)
    print(f"  {'FILE':<22} {'STATUS':<8} {'STT OK':<8} {'INTENT OK':<11} "
          f"{'ACTION OK':<11} {'TIME':>6}")
    print("  " + "-" * 70)
    for r in results:
        tc = r["test"]
        chk = r.get("checks", {})
        row_pass = "PASS" if r["pass"] else "FAIL"
        print(f"  {tc['file']:<22} {row_pass:<8} "
              f"{'yes' if chk.get('stt_produced_text') else 'no ':<8} "
              f"{'yes' if chk.get('intent_correct') else 'no ':<11} "
              f"{'yes' if chk.get('action_correct') else 'no ':<11} "
              f"{r['elapsed']:>5.1f}s")

    print("  " + "-" * 70)
    print(f"  Total: {len(results)}  Passed: {n_pass}  Failed: {n_fail}  "
          f"Duration: {total_elapsed:.2f}s")

    return results


if __name__ == "__main__":
    results = run_integration_tests()
    failed  = sum(1 for r in results if not r["pass"])
    sys.exit(1 if failed else 0)
