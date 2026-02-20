#!/usr/bin/env python3
"""
RASA NLU Test Suite
===================
Tests intent classification and entity extraction by sending 33 text
variations directly to the RASA HTTP API (no voice / STT involved).

Requirements
------------
- RASA server running:  cd rasa && rasa run --enable-api
- OR pass --url to override the server address

Usage
-----
    python tests/test_rasa_nlu.py
    python tests/test_rasa_nlu.py --url http://localhost:5005
    python tests/test_rasa_nlu.py --fail-fast   # stop after first failure
"""

import argparse
import os
import sys
import time
from collections import defaultdict
from datetime import datetime

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RASA_URL = os.environ.get("RASA_URL", "http://localhost:5005")

# ---------------------------------------------------------------------------
# Test corpus  (33 cases)
# ---------------------------------------------------------------------------
TEST_CASES = [
    # ── add_item ──────────────────────────────────────────────────────────
    {"text": "add milk to my list",              "intent": "add_item",    "entity": "milk"},
    {"text": "put eggs on the todo",             "intent": "add_item",    "entity": "eggs"},
    {"text": "I need bread",                     "intent": "add_item",    "entity": "bread"},
    {"text": "can you add apples",               "intent": "add_item",    "entity": "apples"},
    {"text": "throw bananas on the list",        "intent": "add_item",    "entity": "bananas"},
    {"text": "chuck tomatoes on there",          "intent": "add_item",    "entity": "tomatoes"},
    {"text": "buy sugar",                        "intent": "add_item",    "entity": "sugar"},
    {"text": "toss cereal on there",             "intent": "add_item",    "entity": "cereal"},
    {"text": "add buy groceries to my todos",    "intent": "add_item",    "entity": "buy groceries"},
    {"text": "stick yogurt on the list",         "intent": "add_item",    "entity": "yogurt"},
    {"text": "grab some flour",                  "intent": "add_item",    "entity": "flour"},

    # ── remove_item ───────────────────────────────────────────────────────
    {"text": "remove milk from my list",         "intent": "remove_item", "entity": "milk"},
    {"text": "delete eggs from the todo",        "intent": "remove_item", "entity": "eggs"},
    {"text": "take bread off the list",          "intent": "remove_item", "entity": "bread"},
    {"text": "cross off cheese",                 "intent": "remove_item", "entity": "cheese"},
    {"text": "I don't need apples anymore",      "intent": "remove_item", "entity": "apples"},
    {"text": "cancel oranges",                   "intent": "remove_item", "entity": "oranges"},
    {"text": "drop bananas from the list",       "intent": "remove_item", "entity": "bananas"},
    {"text": "scratch rice off the list",        "intent": "remove_item", "entity": "rice"},
    {"text": "get rid of coffee",                "intent": "remove_item", "entity": "coffee"},
    {"text": "ditch sugar",                      "intent": "remove_item", "entity": "sugar"},
    {"text": "erase cereal from the list",       "intent": "remove_item", "entity": "cereal"},

    # ── list_items ────────────────────────────────────────────────────────
    {"text": "what's on my list",                "intent": "list_items",  "entity": None},
    {"text": "show me my todos",                 "intent": "list_items",  "entity": None},
    {"text": "what do I need to buy",            "intent": "list_items",  "entity": None},
    {"text": "list everything",                  "intent": "list_items",  "entity": None},
    {"text": "read out my list",                 "intent": "list_items",  "entity": None},
    {"text": "what are my todos",                "intent": "list_items",  "entity": None},

    # ── clear_list ────────────────────────────────────────────────────────
    {"text": "clear my list",                    "intent": "clear_list",  "entity": None},
    {"text": "delete everything",                "intent": "clear_list",  "entity": None},
    {"text": "start fresh",                      "intent": "clear_list",  "entity": None},
    {"text": "wipe the list",                    "intent": "clear_list",  "entity": None},
    {"text": "empty my list",                    "intent": "clear_list",  "entity": None},
]

ALL_INTENTS = ["add_item", "remove_item", "list_items", "clear_list"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check_server(url: str) -> bool:
    try:
        r = requests.get(f"{url}/status", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def parse_text(text: str, url: str) -> dict | None:
    try:
        r = requests.post(f"{url}/model/parse", json={"text": text}, timeout=10)
        return r.json() if r.status_code == 200 else None
    except Exception as exc:
        print(f"  [ERR] RASA request failed: {exc}")
        return None


def entity_matches(expected: str | None, raw_result: dict) -> bool:
    """Check if the expected entity value appears in any 'item' entity."""
    if expected is None:
        return True
    entities = {e["entity"]: e["value"] for e in raw_result.get("entities", [])}
    actual = entities.get("item", "")
    return expected.lower() in actual.lower()


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

def print_confusion_matrix(results: list):
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in results:
        if "actual_intent" in r:
            matrix[r["test"]["intent"]][r["actual_intent"]] += 1

    col_w = 14
    print("\n  Confusion Matrix  (rows = expected, cols = predicted)")
    print("  " + "-" * (col_w * (len(ALL_INTENTS) + 1) + 2))
    header = f"  {'':>{col_w}}" + "".join(f"{i:>{col_w}}" for i in ALL_INTENTS)
    print(header)
    for expected in ALL_INTENTS:
        row = f"  {expected:>{col_w}}"
        for actual in ALL_INTENTS:
            count = matrix[expected][actual]
            cell = f"[{count}]" if count and expected == actual else str(count)
            row += f"{cell:>{col_w}}"
        print(row)
    print()


def print_confidence_stats(results: list):
    valid = [r for r in results if "confidence" in r]
    if not valid:
        return
    all_c   = [r["confidence"] for r in valid]
    pass_c  = [r["confidence"] for r in valid if r.get("pass")]
    fail_c  = [r["confidence"] for r in valid if not r.get("pass")]

    def avg(lst): return sum(lst) / len(lst) if lst else 0.0

    print(f"  Confidence — overall avg: {avg(all_c):.3f}  "
          f"pass avg: {avg(pass_c):.3f}  "
          f"fail avg: {avg(fail_c):.3f}  "
          f"min: {min(all_c):.3f}  max: {max(all_c):.3f}")


# ---------------------------------------------------------------------------
# Main test runner
# ---------------------------------------------------------------------------

def run_tests(url: str, fail_fast: bool = False) -> list:
    print("=" * 70)
    print("  RASA NLU TEST SUITE")
    print(f"  RASA URL  : {url}")
    print(f"  Test cases: {len(TEST_CASES)}")
    print(f"  Started   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    if not check_server(url):
        print("\n  ERROR: RASA server is not reachable.")
        print("  Start it with:  cd rasa && rasa run --enable-api --port 5005")
        sys.exit(1)

    print(f"\n  {'#':>3}  {'STATUS':<6}  {'CONF':>5}  {'EXPECTED INTENT':<16}  {'ACTUAL INTENT':<16}  TEXT")
    print("  " + "-" * 90)

    results = []
    start_total = time.time()

    for idx, test in enumerate(TEST_CASES, 1):
        text           = test["text"]
        exp_intent     = test["intent"]
        exp_entity     = test["entity"]

        raw = parse_text(text, url)
        if raw is None:
            r = {"test": test, "pass": False, "error": "RASA request failed"}
            results.append(r)
            print(f"  {idx:>3}  {'ERROR':<6}  {'':>5}  {exp_intent:<16}  {'???':<16}  {text}")
            if fail_fast:
                break
            continue

        actual_intent  = raw.get("intent", {}).get("name", "unknown")
        confidence     = raw.get("intent", {}).get("confidence", 0.0)
        intent_ok      = actual_intent == exp_intent
        entity_ok      = entity_matches(exp_entity, raw)
        passed         = intent_ok and entity_ok

        r = {
            "test":          test,
            "actual_intent": actual_intent,
            "actual_entity": {e["entity"]: e["value"] for e in raw.get("entities", [])}.get("item"),
            "confidence":    confidence,
            "intent_ok":     intent_ok,
            "entity_ok":     entity_ok,
            "pass":          passed,
        }
        results.append(r)

        status = "PASS" if passed else "FAIL"
        print(f"  {idx:>3}  {status:<6}  {confidence:>5.2f}  "
              f"{exp_intent:<16}  {actual_intent:<16}  {text}")

        if fail_fast and not passed:
            print("  [fail-fast] Stopping after first failure.")
            break

    elapsed = time.time() - start_total

    # ── Summary report ──────────────────────────────────────────────────
    total  = len(results)
    passed = sum(1 for r in results if r.get("pass"))
    failed = total - passed

    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    print(f"  Total   : {total}")
    print(f"  Passed  : {passed}  ({100 * passed / total:.1f}%)")
    print(f"  Failed  : {failed}  ({100 * failed / total:.1f}%)")
    print(f"  Duration: {elapsed:.2f}s  ({elapsed / total * 1000:.1f} ms/test)")

    # ── Per-intent breakdown ────────────────────────────────────────────
    print("\n  Per-Intent Accuracy")
    print("  " + "-" * 45)
    intent_stats: dict[str, dict] = defaultdict(lambda: {"total": 0, "ok": 0})
    for r in results:
        if "actual_intent" not in r:
            continue
        k = r["test"]["intent"]
        intent_stats[k]["total"] += 1
        if r["intent_ok"]:
            intent_stats[k]["ok"] += 1

    for intent in ALL_INTENTS:
        s = intent_stats[intent]
        if s["total"] == 0:
            continue
        acc = 100 * s["ok"] / s["total"]
        bar = "█" * int(acc / 5)
        print(f"  {intent:<16} {s['ok']:>2}/{s['total']:>2}  ({acc:>5.1f}%)  {bar}")

    # ── Failures detail ─────────────────────────────────────────────────
    failures = [r for r in results if not r.get("pass")]
    if failures:
        print(f"\n  Failed Predictions ({len(failures)})")
        print("  " + "-" * 70)
        for r in failures:
            t = r["test"]
            print(f"  Text      : '{t['text']}'")
            print(f"  Expected  : intent={t['intent']}  entity={t['entity']}")
            print(f"  Got       : intent={r.get('actual_intent','?')}  "
                  f"entity={r.get('actual_entity','none')}  "
                  f"conf={r.get('confidence', 0):.2f}")
            print()

    print_confusion_matrix(results)
    print_confidence_stats(results)
    print()

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="RASA NLU Test Suite")
    parser.add_argument("--url", default=RASA_URL,
                        help="RASA server base URL (default: %(default)s)")
    parser.add_argument("--fail-fast", action="store_true",
                        help="Stop after first failing test")
    args = parser.parse_args()

    results = run_tests(args.url, args.fail_fast)
    failed  = sum(1 for r in results if not r.get("pass"))

    # Non-zero exit if accuracy is below 70 %
    if failed > len(results) * 0.30:
        print(f"  Accuracy below 70 % threshold – exiting with code 1")
        sys.exit(1)

    print("  All tests within acceptable threshold.")
    sys.exit(0)


if __name__ == "__main__":
    main()
