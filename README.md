# Voice-Controlled Todo List App

A complete voice-driven todo manager built with **Flask**, **RASA NLU**, and **SQLite**.
Speak (or type) a command and the app adds, removes, lists, or clears your todos.

---

## What does this app do?

You talk to it (or type), and it manages a to-do list for you.

Say something like *"add milk to my list"* — the app understands what you mean,
figures out you want to **add** an item called **milk**, and saves it to the
database. Say *"what's on my list"* and it reads everything back. Say *"remove
eggs"* and it deletes that item.

**A few example commands:**

| You say | What happens |
|---------|-------------|
| *"add milk to my list"* | Adds "milk" to the todo list |
| *"put eggs on the todo"* | Also adds "eggs" (same intent, different words) |
| *"remove milk"* | Deletes "milk" from the list |
| *"what's on my list"* | Returns everything currently saved |
| *"clear my list"* | Wipes the whole list |

### Where does RASA come in?

The tricky part is that people say the same thing in many different ways.
*"Add milk"*, *"I need milk"*, *"chuck milk on there"* — all mean the same
thing but look completely different as raw text.

**RASA NLU** is the AI layer that solves this. It reads the text and answers
two questions:

- **What does the user want to do?** → called the *intent* (e.g. `add_item`)
- **What are they talking about?** → called the *entity* (e.g. `milk`)

It was trained on dozens of example phrases so it can handle natural,
imperfect speech rather than only exact keyword matches. Without RASA (or the
built-in regex fallback), the app would only understand commands phrased in one
specific way.

---

## Architecture

```
                         ┌──────────────────────────────────────────────┐
                         │              Voice Todo App                   │
                         └──────────────────────────────────────────────┘

 ┌────────────────┐
 │  User Voice    │  .wav file
 │  (microphone)  │──────────┐
 └────────────────┘          │
                             ▼
                  ┌─────────────────────┐
                  │   Flask API         │  POST /api/voice-command
                  │   (port 5000)       │  POST /api/text-command
                  │   app/routes.py     │  GET  /api/todos
                  └──────────┬──────────┘
                             │
              ┌──────────────┴──────────────┐
              │                             │
              ▼                             ▼
 ┌─────────────────────┐       ┌─────────────────────┐
 │  Google STT         │       │  RASA NLP Server    │
 │  SpeechRecognition  │──────▶│  (port 5005)        │
 │  app/stt_handler.py │ text  │  DIETClassifier     │
 └─────────────────────┘       └──────────┬──────────┘
                                           │
                                 intent + entities
                                           │
                                           ▼
                              ┌─────────────────────┐
                              │  Intent Processor   │
                              │  app/routes.py      │
                              └──────────┬──────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    │                   │                      │
                    ▼                   ▼                      ▼
             add_todo()          remove_todo()        get_all_todos()
                    └────────────────────┼────────────────────┘
                                         │
                                         ▼
                              ┌─────────────────────┐
                              │   SQLite DB         │
                              │   todos.db          │
                              └─────────────────────┘
                                         │
                                         ▼
                              ┌─────────────────────┐
                              │   JSON Response     │
                              │   back to client    │
                              └─────────────────────┘
```

---

## Project Structure

```
todo-voice-app/
├── app/
│   ├── __init__.py        Flask application factory
│   ├── routes.py          API endpoints + NLP routing
│   ├── database.py        SQLite CRUD helpers
│   └── stt_handler.py     Google STT via SpeechRecognition
├── rasa/
│   ├── data/
│   │   ├── nlu.yml        Training data (20+ examples per intent)
│   │   ├── test_data.yml  Held-out test examples for `rasa test nlu`
│   │   ├── stories.yml    Minimal dialogue stories
│   │   └── rules.yml      Deterministic response rules
│   ├── domain.yml         Intents, entities, slots, responses
│   ├── config.yml         DIETClassifier pipeline
│   └── models/            Trained model saved here after `rasa train`
├── tests/
│   ├── test_rasa_nlu.py          33-case NLU accuracy test suite
│   ├── test_full_pipeline.py     5-file end-to-end integration tests
│   └── compare_testing_approaches.py  Speed/coverage comparison
├── test_audio/
│   ├── generate_audio.py  Generates .wav files using gTTS
│   ├── add_milk.wav        "Add milk to my list"
│   ├── add_eggs.wav        "Put eggs on the todo"
│   ├── remove_milk.wav     "Remove milk from the list"
│   ├── list_items.wav      "What's on my list"
│   └── edge_case.wav       "Chuck bananas on there"
├── app.py                 Flask entry point
├── requirements.txt       Flask-side dependencies
├── rasa-requirements.txt  RASA dependency (separate venv recommended)
├── run_all_tests.sh        Master test runner
└── README.md              This file
```

---

## Quick-Start (TL;DR)

> Assumes you have cloned the repo and your terminal is inside `todo-voice-app/`.

```bash
# Terminal 1 – Flask app in RASA-free fallback mode (see Bypassing RASA section)
python -m venv venv-app && source venv-app/bin/activate
pip install -r requirements.txt
USE_FALLBACK_NLP=true python app.py
# Wait until you see "Listening on http://localhost:5000" before continuing
```

```bash
# Terminal 2 – generate audio files, then run the pipeline test
source venv-app/bin/activate
python test_audio/generate_audio.py   # must run before the test
python tests/test_full_pipeline.py
```

---

## Full Setup

> All commands below assume your terminal is in the `todo-voice-app/` repo root
> unless a step explicitly changes directory.

### 1. Prerequisites

| Tool    | Version        | Notes                                                         |
|---------|----------------|---------------------------------------------------------------|
| Python  | 3.9+ (Flask)   | Any modern Python works for the Flask app                     |
| Python  | **3.10** (RASA)| RASA 3.x requires Python 3.10 — see Docker section below if unavailable |
| Docker  | any            | Alternative to a local Python 3.10 install for RASA           |
| ffmpeg  | any            | `brew install ffmpeg` (macOS) / `sudo apt install ffmpeg`     |

### 2. Create virtual environments

RASA has heavy TensorFlow dependencies that can conflict with Flask.
Two separate envs are recommended.

```bash
# App environment (any Python 3.9+)
python -m venv venv-app
source venv-app/bin/activate          # Windows: venv-app\Scripts\activate
pip install -r requirements.txt

# RASA environment — requires Python 3.10 (takes 5–10 min to install)
python3.10 -m venv venv-rasa
source venv-rasa/bin/activate
pip install -r rasa-requirements.txt
```

> **Don't have Python 3.10?** Skip the RASA venv steps and choose one of the
> alternatives below: [Docker](#option-a-run-rasa-in-docker) or
> [Fallback NLP](#bypassing-rasa--fallback-nlp-mode-no-rasa-at-all).

---

## Alternatives to a local RASA install

### Option A — Run RASA in Docker (Python 3.10 not available)

If your system Python is 3.11+ or below 3.10, you can run the RASA server inside
Docker while keeping the Flask app running natively.

#### Using `docker run`

```bash
# From the repo root (todo-voice-app/)
docker run -it --rm \
  -v "$(pwd)/rasa:/app" \
  -p 5005:5005 \
  rasa/rasa:3.6.20-full \
  run --enable-api --port 5005 --cors "*"
```

First-time setup (train the model inside the container):

```bash
# 1. Train
docker run -it --rm \
  -v "$(pwd)/rasa:/app" \
  rasa/rasa:3.6.20-full \
  train nlu

# 2. Serve (after training completes and model appears in rasa/models/)
docker run -it --rm \
  -v "$(pwd)/rasa:/app" \
  -p 5005:5005 \
  rasa/rasa:3.6.20-full \
  run --enable-api --port 5005 --cors "*"
```

#### Using `docker-compose`

Create a `docker-compose.yml` in the repo root:

```yaml
version: "3.9"
services:
  rasa:
    image: rasa/rasa:3.6.20-full
    volumes:
      - ./rasa:/app
    ports:
      - "5005:5005"
    command: run --enable-api --port 5005 --cors "*"
```

Then:

```bash
# Train first (one-off)
docker compose run --rm rasa train nlu

# Start the server
docker compose up rasa
```

Verify it is healthy:

```bash
curl http://localhost:5005/status
```

The Flask app connects to `http://localhost:5005` regardless of whether RASA is
running in Docker or a local venv — no code changes needed.

---

### Option B — Bypassing RASA — Fallback NLP Mode (no RASA at all)

If you don't want to run RASA at all (no Docker, no Python 3.10, just a quick
smoke test), the app has a built-in regex-based NLP fallback.

**Enable it with one environment variable:**

```bash
# macOS / Linux
USE_FALLBACK_NLP=true python app.py

# Windows (PowerShell)
$env:USE_FALLBACK_NLP="true"; python app.py

# Windows (cmd)
set USE_FALLBACK_NLP=true && python app.py
```

The startup banner confirms fallback is active:

```
════════════════════════════════════════════════════════════
  Voice Todo App
  Listening on  http://localhost:5000
  RASA URL      http://localhost:5005
  Fallback NLP  TRUE  ← regex mode, no RASA needed
════════════════════════════════════════════════════════════
```

**How it works:** instead of calling the RASA server, `app/routes.py` runs a
small set of keyword/regex rules to classify the intent and extract the item
name from the raw text.

**What works in fallback mode:**

| Feature | Works? | Notes |
|---------|--------|-------|
| Text commands (`/api/text-command`) | Yes | All four intents supported |
| Voice commands (`/api/voice-command`) | Yes | STT still runs via Google |
| `test_full_pipeline.py` | Yes | All 5 audio tests pass |
| `test_rasa_nlu.py` | No | Requires a live RASA server |
| `compare_testing_approaches.py` | Partial | RASA text block is skipped |

**Limitations vs RASA:**

- No ML confidence scores — intent matching is exact keyword lookup
- Unusual phrasing (e.g. *"chuck bananas on there"*) may not be recognised
- No entity extraction for multi-word items with complex phrasing
- Not suitable for production or accuracy benchmarking

**Use fallback mode when:**
- You just want to verify the Flask app and database work end-to-end
- Python 3.10 is unavailable and Docker is not an option
- Running in CI without a RASA server

---

### 3. Generate audio test files

> Run from the repo root (`todo-voice-app/`).

```bash
source venv-app/bin/activate
python test_audio/generate_audio.py
```

Expected output:
```
[add_milk.wav]    Text: 'Add milk to my list'   → Saved via pydub
[add_eggs.wav]    Text: 'Put eggs on the todo'  → Saved via pydub
[remove_milk.wav] Text: 'Remove milk ...'       → Saved via pydub
[list_items.wav]  Text: "What's on my list"     → Saved via pydub
[edge_case.wav]   Text: 'Chuck bananas on there'→ Saved via pydub
```

### 4. Train the RASA model

```bash
source venv-rasa/bin/activate
cd rasa                  # steps 4 and 5 run from inside rasa/

# NLU-only (faster, ~2 min)
rasa train nlu

# Full model with dialogue (needed for rasa shell)
rasa train
```

Model is saved to `rasa/models/`.

### 5. Start the RASA server

```bash
# In venv-rasa, from the rasa/ directory:
rasa run --enable-api --port 5005 --cors "*"
```

Verify:
```bash
curl http://localhost:5005/status
```

### 6. Start the Flask app

```bash
# Navigate back to the repo root if you are still inside rasa/
cd ..                             # skip if already in todo-voice-app/

source venv-app/bin/activate
python app.py
```

Expected output:
```
════════════════════════════════════════════════════════════
  Voice Todo App
  Listening on  http://localhost:5000
  RASA URL      http://localhost:5005
  Fallback NLP  false
════════════════════════════════════════════════════════════
```

---

## Running the Tests

> **Prefer a UI?** All terminal tests below have a visual equivalent in the
> built-in **Test Dashboard** — open **http://localhost:5000** in your browser
> while the Flask app is running. See [Using the Test Dashboard (UI)](#using-the-test-dashboard-ui) below.

### RASA-free smoke test (no RASA server needed)

> Prerequisites: audio files generated (`python test_audio/generate_audio.py`).

```bash
# Run from repo root (todo-voice-app/)
USE_FALLBACK_NLP=true python app.py &
sleep 3                          # give Flask time to start before running tests
python tests/test_full_pipeline.py
```

### RASA NLU text test (33 variations, no audio)

```bash
# Requires RASA server running on port 5005
python tests/test_rasa_nlu.py
```

Expected output (after model is trained):
```
══════════════════════════════════════════════════════════════════════
  RASA NLU TEST SUITE
  RASA URL  : http://localhost:5005
  Test cases: 33
══════════════════════════════════════════════════════════════════════

   1  PASS   0.98  add_item         add_item         add milk to my list
   2  PASS   0.97  add_item         add_item         put eggs on the todo
   3  PASS   0.94  add_item         add_item         I need bread
  ...
  33  PASS   0.91  clear_list       clear_list       wipe the list

  Passed  : 31  (93.9%)
  Accuracy above 70 % threshold.
```

### Full pipeline integration test (5 audio files → Flask → RASA → DB)

> Prerequisites: Flask running (step 6), RASA server running (step 5), and audio
> files generated (step 3). Run from the repo root.

```bash
python tests/test_full_pipeline.py
```

Expected output:
```
  ── [1/5] Standard: Add milk via voice
      File : add_milk.wav
      Status     : PASS ✓  (3.21s)
      STT text   : 'add milk to my list'
      Intent     : add_item  (conf 0.98)
      Action     : added
      Message    : Added "milk" to your todo list.
```

### Testing approaches comparison

```bash
python tests/compare_testing_approaches.py
```

Expected output:
```
  TESTING APPROACHES COMPARISON
  ──────────────────────────────────────────────────────────────────────
  Approach                         # Tests  Passed   Accuracy   Total (s)  ms / test
  Manual (1 test)                        1       1   100%        2.35      2350.0
  RASA Text (30 tests)                  30      29    97%        4.12       137.3
  Full Pipeline (5 files)                5       4    80%       18.70      3740.0

  Insight: RASA text tests ran 6× more variations in 27× less time per test.
```

### Run everything at once

```bash
chmod +x run_all_tests.sh
./run_all_tests.sh
```

---

## Using the Test Dashboard (UI)

Every test you can run from the terminal has a point-and-click equivalent in the
web dashboard. Open **http://localhost:5000** after starting the Flask app —
you will see five tabs across the top.

| Tab | Equivalent terminal command | What you can do |
|-----|----------------------------|-----------------|
| **Setup** | *(no direct equivalent)* | Start/stop the RASA server, train the NLU model, toggle fallback mode, see which model is active |
| **Full Pipeline** | `python tests/test_full_pipeline.py` | Edit the list of `.wav` test cases, generate missing audio files, run all pipeline tests, and see per-file STT text, intent, confidence, and action results |
| **RASA NLU** | `python tests/test_rasa_nlu.py` | Add/edit text test cases, run NLU classification, inspect the confusion matrix and per-intent accuracy chart |
| **Compare** | `python tests/compare_testing_approaches.py` | Run all three approaches (manual, RASA text, full pipeline) side-by-side and see a bar chart of speed vs coverage |
| **Record & Test** | *(no terminal equivalent)* | Test an **individual recording** in real time — record from your microphone, play it back, send it to the API, and instantly see the transcribed text, predicted intent, confidence score, extracted entities, and the action taken |

### Testing individual recordings to see the intent

The **Record & Test** tab lets you verify the full STT → NLU pipeline for any
spoken phrase without writing a single line of code:

1. Go to **http://localhost:5000** and click the **Record & Test** tab.
2. Click the microphone button (it turns red and pulses while recording).
3. Say your command, then click again to stop.
4. Use the audio player to preview the recording.
5. Click **Send to Flask API** — the right panel immediately shows:
   - **STT** — what Google Speech-to-Text heard
   - **Intent** — the NLU-predicted intent (`add_item`, `remove_item`, etc.)
   - **Confidence** — the model's confidence score (0 – 1)
   - **Entities** — extracted item names
   - **Action** — what the app did (`added`, `removed`, `listed`, `cleared`)
   - **Raw JSON** — the full API response for debugging

This is the fastest way to check whether an unusual phrase (e.g. *"chuck
bananas on there"*) is classified correctly before adding it to the test suite.

---

## Manual curl Commands

```bash
# Add an item via text
curl -X POST http://localhost:5000/api/text-command \
  -H "Content-Type: application/json" \
  -d '{"text": "add milk to my list"}'

# Remove an item
curl -X POST http://localhost:5000/api/text-command \
  -H "Content-Type: application/json" \
  -d '{"text": "remove milk from my list"}'

# List all todos
curl http://localhost:5000/api/todos

# Clear the list
curl -X POST http://localhost:5000/api/text-command \
  -H "Content-Type: application/json" \
  -d '{"text": "clear my list"}'

# Voice command (WAV file)
curl -X POST http://localhost:5000/api/voice-command \
  -F "audio=@test_audio/add_milk.wav"
```

---

## What Each Test Layer Validates

| Layer | File | Validates |
|-------|------|-----------|
| **RASA NLU** | `test_rasa_nlu.py` | Intent classification accuracy, entity extraction, confidence scores, confusion matrix – pure NLP, no I/O |
| **Integration** | `test_full_pipeline.py` | Full STT → RASA → DB pipeline, validates each stage independently, checks DB state after each test |
| **Comparison** | `compare_testing_approaches.py` | Documents the speed/coverage trade-off between manual, text, and voice testing |

---

## Supported Intents

| Intent | Example phrases |
|--------|----------------|
| `add_item` | "add milk", "put eggs on the list", "chuck bananas on there", "I need bread" |
| `remove_item` | "remove milk", "delete eggs", "ditch sugar", "I don't need apples anymore" |
| `list_items` | "what's on my list", "show me my todos", "read out my list" |
| `clear_list` | "clear my list", "delete everything", "start fresh", "nuke the list" |

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `RASA_URL` | `http://localhost:5005` | RASA server address |
| `FLASK_URL` | `http://localhost:5000` | Flask server address (used by tests) |
| `USE_FALLBACK_NLP` | `false` | Use regex NLP instead of RASA (for quick testing) |
| `PORT` | `5000` | Flask listen port |
| `FLASK_DEBUG` | `true` | Enable Flask debug mode |

---

## Troubleshooting

**`Could not understand audio`** – gTTS audio may need different sample rate.
Run `generate_audio.py` again; check that `pydub` + `ffmpeg` are installed.

**`Cannot connect to RASA server`** – Start RASA with:
```bash
source venv-rasa/bin/activate && cd rasa && rasa run --enable-api
```
Or skip RASA entirely with the built-in fallback NLP — see [Bypassing RASA — Fallback NLP Mode](#bypassing-rasa--fallback-nlp-mode).

**RASA accuracy below 70%** – The model needs more training data or more epochs.
Edit `rasa/config.yml`, increase `epochs` under `DIETClassifier`, then `rasa train nlu`.

**`ModuleNotFoundError: pydub`** – `pip install pydub` in your app venv.

**`ffmpeg not found`** – `brew install ffmpeg` (macOS) or `sudo apt install ffmpeg`.

**`ERROR: Could not find a version that satisfies the requirement rasa`** or
**`Python 3.10 is required`** – RASA 3.x only supports Python 3.10.
Check your version with `python --version`. If it is not 3.10, either:
- Install Python 3.10 via [python.org](https://www.python.org/downloads/) or `pyenv install 3.10`, **or**
- Use the Docker approach described in [Running RASA with Docker](#running-rasa-with-docker-python-310-not-available).
