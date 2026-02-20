#!/usr/bin/env python3
"""
Testing Approaches Comparison
==============================
Demonstrates the time/effort trade-offs between three testing strategies:

  1. Manual (simulated) – one request at a time, with human-like pauses
  2. RASA text testing  – 30 text variations directly against RASA
  3. Full pipeline      – 5 audio files through Flask (STT + NLP + DB)

Outputs a comparison table at the end.

Prerequisites
-------------
  Flask running   : python app.py          (port 5000)
  RASA running    : rasa run --enable-api  (port 5005)
  Audio files     : python test_audio/generate_audio.py

Usage
-----
  python tests/compare_testing_approaches.py
  python tests/compare_testing_approaches.py --skip-voice   # skip audio tests
"""

import argparse
import os
import sys
import time
from datetime import datetime

import requests

FLASK_URL = os.environ.get("FLASK_URL", "http://localhost:5000")
RASA_URL  = os.environ.get("RASA_URL",  "http://localhost:5005")
AUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "test_audio")

# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

MANUAL_SAMPLE = {
    "text":            "add milk to my list",
    "expected_intent": "add_item",
    "expected_item":   "milk",
}

RASA_TEXT_SAMPLES = [
    # add_item
    ("add milk to my list",           "add_item"),
    ("put eggs on the todo",          "add_item"),
    ("I need bread",                  "add_item"),
    ("can you add apples",            "add_item"),
    ("throw bananas on the list",     "add_item"),
    ("chuck tomatoes on there",       "add_item"),
    ("buy sugar",                     "add_item"),
    ("toss cereal on there",          "add_item"),
    ("stick yogurt on the list",      "add_item"),
    ("grab some flour",               "add_item"),
    # remove_item
    ("remove milk from my list",      "remove_item"),
    ("delete eggs from the todo",     "remove_item"),
    ("take bread off the list",       "remove_item"),
    ("cross off cheese",              "remove_item"),
    ("I don't need apples anymore",   "remove_item"),
    ("cancel oranges",                "remove_item"),
    ("drop bananas from the list",    "remove_item"),
    ("scratch rice off the list",     "remove_item"),
    ("get rid of coffee",             "remove_item"),
    ("ditch sugar",                   "remove_item"),
    # list_items
    ("what's on my list",             "list_items"),
    ("show me my todos",              "list_items"),
    ("what do I need to buy",         "list_items"),
    ("list everything",               "list_items"),
    ("read out my list",              "list_items"),
    ("what are my todos",             "list_items"),
    # clear_list
    ("clear my list",                 "clear_list"),
    ("delete everything",             "clear_list"),
    ("start fresh",                   "clear_list"),
    ("wipe the list",                 "clear_list"),
]

AUDIO_TEST_FILES = [
    ("add_milk.wav",    "add_item"),
    ("add_eggs.wav",    "add_item"),
    ("remove_milk.wav", "remove_item"),
    ("list_items.wav",  "list_items"),
    ("edge_case.wav",   "add_item"),
]

# ---------------------------------------------------------------------------
# Probe helpers
# ---------------------------------------------------------------------------

def server_up(url: str, path: str = "/status") -> bool:
    try:
        r = requests.get(f"{url}{path}", timeout=4)
        return r.status_code == 200
    except Exception:
        return False


def rasa_parse(text: str) -> tuple[str, float]:
    """Return (intent, confidence). Returns ('error', 0) on failure."""
    try:
        r = requests.post(f"{RASA_URL}/model/parse", json={"text": text}, timeout=10)
        if r.status_code == 200:
            d = r.json()
            return d["intent"]["name"], d["intent"]["confidence"]
    except Exception:
        pass
    return "error", 0.0


def flask_text(text: str) -> dict:
    try:
        r = requests.post(f"{FLASK_URL}/api/text-command",
                          json={"text": text}, timeout=15)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


def flask_voice(file_path: str) -> dict:
    try:
        with open(file_path, "rb") as f:
            r = requests.post(
                f"{FLASK_URL}/api/voice-command",
                files={"audio": (os.path.basename(file_path), f, "audio/wav")},
                timeout=40,
            )
        return r.json() if r.status_code == 200 else {}
    except FileNotFoundError:
        return {"error": f"File not found: {file_path}"}
    except Exception as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Approach 1: Manual (simulated)
# ---------------------------------------------------------------------------

def run_manual_test() -> dict:
    print("\n" + "─" * 60)
    print("  APPROACH 1 — Manual Testing (simulated, 1 request)")
    print("─" * 60)

    # Simulate human delay: reading the result, typing the next command, etc.
    HUMAN_OVERHEAD_SECONDS = 2.0

    text = MANUAL_SAMPLE["text"]
    print(f"  Sending: '{text}'")

    start = time.time()
    # Simulate human picking up mic, speaking, waiting for result
    time.sleep(HUMAN_OVERHEAD_SECONDS)
    resp  = flask_text(text)
    elapsed = time.time() - start

    if resp:
        intent = resp.get("intent", "?")
        action = resp.get("result", {}).get("action", "?")
        print(f"  → Intent: {intent}  Action: {action}")
        print(f"  Duration (incl. {HUMAN_OVERHEAD_SECONDS}s simulated overhead): {elapsed:.2f}s")
        ok = intent == MANUAL_SAMPLE["expected_intent"]
    else:
        print("  → FAILED (server unreachable or returned error)")
        ok = False

    return {
        "approach":    "Manual (1 test)",
        "n_tests":     1,
        "n_passed":    1 if ok else 0,
        "elapsed":     elapsed,
        "per_test_ms": elapsed * 1000,
        "accuracy":    "100%" if ok else "0%",
        "notes":       f"Includes {HUMAN_OVERHEAD_SECONDS}s simulated human overhead",
    }


# ---------------------------------------------------------------------------
# Approach 2: RASA text testing
# ---------------------------------------------------------------------------

def run_rasa_text_tests() -> dict:
    print("\n" + "─" * 60)
    print(f"  APPROACH 2 — RASA Text Testing ({len(RASA_TEXT_SAMPLES)} variations)")
    print("─" * 60)

    if not server_up(RASA_URL):
        print("  SKIPPED – RASA server not running.")
        return {
            "approach":    "RASA Text (30 tests)",
            "n_tests":     len(RASA_TEXT_SAMPLES),
            "n_passed":    0,
            "elapsed":     0.0,
            "per_test_ms": 0.0,
            "accuracy":    "N/A",
            "notes":       "RASA server not running – skipped",
        }

    passed = 0
    start  = time.time()

    for text, expected in RASA_TEXT_SAMPLES:
        intent, conf = rasa_parse(text)
        ok = intent == expected
        if ok:
            passed += 1
        status = "✓" if ok else "✗"
        print(f"    {status} [{conf:.2f}] {intent:<16}  '{text}'")

    elapsed = time.time() - start
    accuracy = f"{100 * passed / len(RASA_TEXT_SAMPLES):.0f}%"
    print(f"\n  Passed {passed}/{len(RASA_TEXT_SAMPLES)}  Accuracy: {accuracy}  "
          f"Duration: {elapsed:.2f}s")

    return {
        "approach":    f"RASA Text ({len(RASA_TEXT_SAMPLES)} tests)",
        "n_tests":     len(RASA_TEXT_SAMPLES),
        "n_passed":    passed,
        "elapsed":     elapsed,
        "per_test_ms": elapsed / len(RASA_TEXT_SAMPLES) * 1000,
        "accuracy":    accuracy,
        "notes":       "Pure NLP, no audio/STT involved",
    }


# ---------------------------------------------------------------------------
# Approach 3: Full pipeline (audio files)
# ---------------------------------------------------------------------------

def run_full_pipeline_tests(skip_missing: bool = True) -> dict:
    print("\n" + "─" * 60)
    print(f"  APPROACH 3 — Full Pipeline ({len(AUDIO_TEST_FILES)} audio files)")
    print("─" * 60)

    if not server_up(FLASK_URL, "/api/todos"):
        print("  SKIPPED – Flask server not running.")
        return {
            "approach":    f"Full Pipeline ({len(AUDIO_TEST_FILES)} files)",
            "n_tests":     len(AUDIO_TEST_FILES),
            "n_passed":    0,
            "elapsed":     0.0,
            "per_test_ms": 0.0,
            "accuracy":    "N/A",
            "notes":       "Flask server not running – skipped",
        }

    # Reset DB
    flask_text("clear my list")
    # Pre-add milk so remove_milk.wav can find it
    flask_text("add milk to my list")

    passed = 0
    start  = time.time()

    for filename, expected_intent in AUDIO_TEST_FILES:
        file_path = os.path.join(AUDIO_DIR, filename)

        if not os.path.exists(file_path):
            if skip_missing:
                print(f"    ⚠  {filename:<22} SKIPPED (file not found)")
                continue
            else:
                print(f"    ✗  {filename:<22} MISSING")
                continue

        t0   = time.time()
        resp = flask_voice(file_path)
        dur  = time.time() - t0

        if "error" in resp and not resp.get("intent"):
            print(f"    ✗  {filename:<22} ERROR – {resp.get('error', '?')} ({dur:.1f}s)")
            continue

        intent = resp.get("intent", "?")
        ok     = intent == expected_intent
        if ok:
            passed += 1
        status = "✓" if ok else "✗"
        stt    = resp.get("transcribed_text", "?")
        print(f"    {status}  {filename:<22} intent={intent:<14} "
              f"stt='{stt}'  ({dur:.1f}s)")

    elapsed = time.time() - start
    n_total  = len(AUDIO_TEST_FILES)
    accuracy = f"{100 * passed / n_total:.0f}%" if n_total else "N/A"
    print(f"\n  Passed {passed}/{n_total}  Accuracy: {accuracy}  Duration: {elapsed:.2f}s")

    return {
        "approach":    f"Full Pipeline ({n_total} files)",
        "n_tests":     n_total,
        "n_passed":    passed,
        "elapsed":     elapsed,
        "per_test_ms": (elapsed / n_total * 1000) if n_total else 0,
        "accuracy":    accuracy,
        "notes":       "STT + RASA NLP + SQLite DB",
    }


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def print_comparison_table(rows: list[dict]):
    print("\n" + "=" * 80)
    print("  TESTING APPROACHES COMPARISON")
    print("=" * 80)

    col = {
        "Approach":    32,
        "# Tests":      7,
        "Passed":       7,
        "Accuracy":    10,
        "Total (s)":   10,
        "ms / test":   10,
    }

    header = "  " + "".join(f"{k:<{v}}" for k, v in col.items())
    print(header)
    print("  " + "-" * 78)

    for r in rows:
        line = (
            f"  {r['approach']:<32}"
            f"{r['n_tests']:<7}"
            f"{r['n_passed']:<7}"
            f"{r['accuracy']:<10}"
            f"{r['elapsed']:<10.2f}"
            f"{r['per_test_ms']:<10.1f}"
        )
        print(line)

    print("  " + "-" * 78)

    # Efficiency insight
    rasa_row = next((r for r in rows if "RASA Text" in r["approach"]), None)
    pipe_row  = next((r for r in rows if "Full Pipeline" in r["approach"]), None)

    if rasa_row and pipe_row and rasa_row["elapsed"] > 0 and pipe_row["elapsed"] > 0:
        n_equiv = rasa_row["n_tests"] / pipe_row["n_tests"] if pipe_row["n_tests"] else 1
        speedup = pipe_row["per_test_ms"] / rasa_row["per_test_ms"] if rasa_row["per_test_ms"] else 1
        print(f"\n  Insight: RASA text tests ran {n_equiv:.0f}× more variations "
              f"in {speedup:.1f}× less time per test than the full pipeline.")
        print("  Use text tests for rapid iteration; full pipeline for release validation.")

    print("\n  Notes:")
    for r in rows:
        print(f"    • {r['approach']:<30} – {r['notes']}")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-voice", action="store_true",
                        help="Skip full-pipeline audio tests")
    args = parser.parse_args()

    print("=" * 70)
    print("  TESTING APPROACHES COMPARISON SCRIPT")
    print(f"  Flask URL : {FLASK_URL}")
    print(f"  RASA URL  : {RASA_URL}")
    print(f"  Started   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    results = []

    results.append(run_manual_test())
    results.append(run_rasa_text_tests())

    if not args.skip_voice:
        results.append(run_full_pipeline_tests())
    else:
        print("\n  Approach 3 skipped (--skip-voice flag).")

    print_comparison_table(results)


if __name__ == "__main__":
    main()
