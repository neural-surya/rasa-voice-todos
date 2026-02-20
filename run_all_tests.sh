#!/usr/bin/env bash
# =============================================================================
#  run_all_tests.sh  –  Master test runner for the Voice Todo App
#
#  What it does:
#    1. Checks that both servers (Flask + RASA) are running
#    2. Generates audio test fixtures (if missing)
#    3. Runs RASA NLU text tests
#    4. Runs full-pipeline integration tests
#    5. Runs the comparison script
#    6. Prints a final summary
#
#  Usage:
#    chmod +x run_all_tests.sh
#    ./run_all_tests.sh
#
#  Environment overrides:
#    FLASK_URL=http://localhost:5000   (default)
#    RASA_URL=http://localhost:5005    (default)
#    SKIP_AUDIO_GEN=1                 skip audio generation step
#    SKIP_VOICE_TESTS=1               skip integration / comparison voice tests
# =============================================================================

set -e   # exit on unhandled error

FLASK_URL="${FLASK_URL:-http://localhost:5000}"
RASA_URL="${RASA_URL:-http://localhost:5005}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'   # No Colour

banner() {
    echo ""
    echo -e "${CYAN}════════════════════════════════════════════════════════════${NC}"
    echo -e "${CYAN}  $1${NC}"
    echo -e "${CYAN}════════════════════════════════════════════════════════════${NC}"
}

pass() { echo -e "  ${GREEN}✓${NC}  $1"; }
fail() { echo -e "  ${RED}✗${NC}  $1"; }
warn() { echo -e "  ${YELLOW}!${NC}  $1"; }

TOTAL_STEPS=0
PASSED_STEPS=0

run_step() {
    local name="$1"
    shift
    TOTAL_STEPS=$((TOTAL_STEPS + 1))
    banner "$name"
    if "$@"; then
        pass "$name completed successfully"
        PASSED_STEPS=$((PASSED_STEPS + 1))
    else
        fail "$name FAILED (exit code $?)"
    fi
}

# ── 0. Preflight checks ────────────────────────────────────────────────────────
banner "Preflight Checks"

# Flask server
if curl -sf "${FLASK_URL}/api/todos" > /dev/null 2>&1; then
    pass "Flask server reachable at ${FLASK_URL}"
else
    fail "Flask server NOT running at ${FLASK_URL}"
    echo "     Start it in another terminal:  python app.py"
    echo "     (RASA-free mode: USE_FALLBACK_NLP=true python app.py)"
    echo ""
fi

# RASA server
if curl -sf "${RASA_URL}/status" > /dev/null 2>&1; then
    pass "RASA server reachable at ${RASA_URL}"
else
    warn "RASA server NOT running at ${RASA_URL}"
    echo "     RASA tests will be skipped."
    echo "     Start it:  cd rasa && rasa run --enable-api --port 5005"
    SKIP_RASA_TESTS=1
fi

# ── 1. Generate audio fixtures ─────────────────────────────────────────────────
if [ -z "${SKIP_AUDIO_GEN}" ]; then
    AUDIO_FILES=("add_milk.wav" "add_eggs.wav" "remove_milk.wav" "list_items.wav" "edge_case.wav")
    NEED_GEN=0
    for f in "${AUDIO_FILES[@]}"; do
        [ ! -f "${SCRIPT_DIR}/test_audio/${f}" ] && NEED_GEN=1 && break
    done

    if [ "${NEED_GEN}" -eq 1 ]; then
        run_step "Generate Audio Test Fixtures" \
            python "${SCRIPT_DIR}/test_audio/generate_audio.py"
    else
        pass "Audio fixtures already exist – skipping generation"
    fi
else
    warn "SKIP_AUDIO_GEN=1 – skipping audio generation"
fi

# ── 2. RASA NLU tests ──────────────────────────────────────────────────────────
if [ -z "${SKIP_RASA_TESTS}" ]; then
    run_step "RASA NLU Text Tests (33 variations)" \
        python "${SCRIPT_DIR}/tests/test_rasa_nlu.py" --url "${RASA_URL}"
else
    warn "Skipping RASA NLU tests (RASA server not running)"
fi

# ── 3. Full pipeline integration tests ────────────────────────────────────────
if [ -z "${SKIP_VOICE_TESTS}" ]; then
    FLASK_URL="${FLASK_URL}" \
    run_step "Full Pipeline Integration Tests (5 audio files)" \
        python "${SCRIPT_DIR}/tests/test_full_pipeline.py"
else
    warn "SKIP_VOICE_TESTS=1 – skipping voice pipeline tests"
fi

# ── 4. Comparison script ───────────────────────────────────────────────────────
VOICE_FLAG=""
[ -n "${SKIP_VOICE_TESTS}" ] && VOICE_FLAG="--skip-voice"

FLASK_URL="${FLASK_URL}" RASA_URL="${RASA_URL}" \
run_step "Testing Approaches Comparison" \
    python "${SCRIPT_DIR}/tests/compare_testing_approaches.py" ${VOICE_FLAG}

# ── Final summary ──────────────────────────────────────────────────────────────
banner "Final Summary"
echo "  Steps passed : ${PASSED_STEPS} / ${TOTAL_STEPS}"
echo ""

if [ "${PASSED_STEPS}" -eq "${TOTAL_STEPS}" ]; then
    echo -e "  ${GREEN}All steps completed successfully!${NC}"
    exit 0
else
    FAILED=$((TOTAL_STEPS - PASSED_STEPS))
    echo -e "  ${RED}${FAILED} step(s) failed.${NC}  Review output above."
    exit 1
fi
