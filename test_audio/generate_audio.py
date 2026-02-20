#!/usr/bin/env python3
"""
Generate Test Audio Files
==========================
Creates 5 .wav files used by the integration tests.

Audio pipeline:
    gTTS  →  MP3 bytes  →  WAV file

Conversion priority (first that succeeds wins):
  1. pydub   – pip install pydub  (needs ffmpeg for MP3 decode on Linux/Windows)
  2. afconvert – macOS built-in   (no extra install needed)
  3. ffmpeg  – brew install ffmpeg
  4. error   – explains what to install

Usage
-----
    python test_audio/generate_audio.py

Dependencies
------------
    pip install gTTS pydub
    # macOS  : afconvert is built-in – nothing extra needed
    # Ubuntu : sudo apt-get install ffmpeg
    # Windows: https://ffmpeg.org/download.html
"""

import io
import os
import subprocess
import sys
import wave

# ── Try to import optional libraries ─────────────────────────────────────────

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

try:
    from pydub import AudioSegment
    HAS_PYDUB = True
except ImportError:
    HAS_PYDUB = False

# ── Samples ──────────────────────────────────────────────────────────────────

SAMPLES = [
    ("add_milk.wav",    "Add milk to my list"),
    ("add_eggs.wav",    "Put eggs on the todo"),
    ("remove_milk.wav", "Remove milk from the list"),
    ("list_items.wav",  "What's on my list"),
    ("edge_case.wav",   "throw bananas on the list"),   # slang – gTTS-pronounceable
]

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ── Conversion helpers ────────────────────────────────────────────────────────

def mp3_bytes_to_wav_pydub(mp3_bytes: bytes, wav_path: str) -> bool:
    """Convert MP3 bytes to WAV using pydub. Returns True on success."""
    try:
        seg = AudioSegment.from_file(io.BytesIO(mp3_bytes), format="mp3")
        # Normalise to mono 16 kHz 16-bit – ideal for speech recognition
        seg = seg.set_channels(1).set_frame_rate(16000).set_sample_width(2)
        seg.export(wav_path, format="wav")
        return True
    except Exception as exc:
        print(f"    pydub error: {exc}")
        return False


def mp3_bytes_to_wav_afconvert(mp3_bytes: bytes, wav_path: str) -> bool:
    """Convert MP3 bytes to WAV using macOS built-in afconvert. No extra install needed."""
    tmp_mp3 = wav_path.replace(".wav", "_tmp.mp3")
    try:
        with open(tmp_mp3, "wb") as f:
            f.write(mp3_bytes)
        result = subprocess.run(
            [
                "afconvert",
                "-f", "WAVE",       # output format: WAV
                "-d", "LEI16@16000", # 16-bit little-endian PCM at 16 kHz
                "-c", "1",           # mono
                tmp_mp3,
                wav_path,
            ],
            capture_output=True,
            timeout=30,
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False   # not macOS
    except Exception as exc:
        print(f"    afconvert error: {exc}")
        return False
    finally:
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)


def mp3_bytes_to_wav_ffmpeg(mp3_bytes: bytes, wav_path: str) -> bool:
    """Convert MP3 bytes to WAV using ffmpeg subprocess. Returns True on success."""
    tmp_mp3 = wav_path.replace(".wav", "_tmp.mp3")
    try:
        with open(tmp_mp3, "wb") as f:
            f.write(mp3_bytes)
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", tmp_mp3,
                "-ar", "16000",      # 16 kHz sample rate
                "-ac", "1",          # mono
                "-sample_fmt", "s16",
                wav_path,
            ],
            capture_output=True,
            timeout=30,
        )
        return result.returncode == 0
    except FileNotFoundError:
        print("    ffmpeg not found in PATH.")
        return False
    except Exception as exc:
        print(f"    ffmpeg error: {exc}")
        return False
    finally:
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)


def save_as_mp3_renamed_wav(mp3_bytes: bytes, wav_path: str) -> bool:
    """
    Last-resort: save MP3 data with a .wav extension and print a clear error.
    SpeechRecognition CANNOT decode this – it will always fail STT.
    """
    with open(wav_path, "wb") as f:
        f.write(mp3_bytes)
    print("    ERROR: saved as MP3 bytes inside a .wav file.")
    print("    STT transcription WILL FAIL.")
    print("    Fix: install ffmpeg  (macOS: brew install ffmpeg)")
    return False   # signal that conversion did not actually succeed


def create_silent_wav(wav_path: str, duration_s: float = 1.5):
    """
    Emergency fallback: write a silent WAV file so downstream tests
    can at least detect the file exists and fail gracefully.
    """
    n_channels = 1
    sampwidth  = 2       # 16-bit
    framerate  = 16000
    n_frames   = int(framerate * duration_s)

    with wave.open(wav_path, "w") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(framerate)
        wf.writeframes(b"\x00" * n_frames * sampwidth * n_channels)

    print(f"    Created silent placeholder WAV: {wav_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def generate_all():
    import shutil
    has_afconvert = bool(shutil.which("afconvert"))
    has_ffmpeg    = bool(shutil.which("ffmpeg"))

    print("=" * 60)
    print("  Generating test audio files")
    print(f"  Output dir  : {OUTPUT_DIR}")
    print(f"  gTTS        : {'available' if HAS_GTTS else 'NOT installed  (pip install gTTS)'}")
    print(f"  pydub       : {'available' if HAS_PYDUB else 'NOT installed  (pip install pydub)'}")
    print(f"  afconvert   : {'available (macOS built-in)' if has_afconvert else 'not found'}")
    print(f"  ffmpeg      : {'available' if has_ffmpeg else 'not found     (brew install ffmpeg)'}")
    print("=" * 60)

    if not HAS_GTTS:
        print("\nERROR: gTTS is required.  Install with:  pip install gTTS")
        sys.exit(1)

    for filename, text in SAMPLES:
        wav_path = os.path.join(OUTPUT_DIR, filename)
        print(f"\n  [{filename}]")
        print(f"    Text : '{text}'")

        # 1. Generate MP3 with gTTS (uses Google TTS API)
        try:
            tts = gTTS(text=text, lang="en", slow=False)
            mp3_buf = io.BytesIO()
            tts.write_to_fp(mp3_buf)
            mp3_bytes = mp3_buf.getvalue()
        except Exception as exc:
            print(f"    gTTS failed: {exc}")
            print("    Creating silent placeholder …")
            create_silent_wav(wav_path)
            continue

        # 2. Convert MP3 → WAV  (try pydub → afconvert → ffmpeg → error)
        if HAS_PYDUB and mp3_bytes_to_wav_pydub(mp3_bytes, wav_path):
            size = os.path.getsize(wav_path)
            print(f"    Saved via pydub      : {wav_path}  ({size:,} bytes)")
        elif mp3_bytes_to_wav_afconvert(mp3_bytes, wav_path):
            size = os.path.getsize(wav_path)
            print(f"    Saved via afconvert  : {wav_path}  ({size:,} bytes)")
        elif mp3_bytes_to_wav_ffmpeg(mp3_bytes, wav_path):
            size = os.path.getsize(wav_path)
            print(f"    Saved via ffmpeg     : {wav_path}  ({size:,} bytes)")
        else:
            save_as_mp3_renamed_wav(mp3_bytes, wav_path)
            print("    Install ffmpeg (brew install ffmpeg) then re-run this script.")

    print("\n  Done.  Generated files:")
    for filename, _ in SAMPLES:
        path = os.path.join(OUTPUT_DIR, filename)
        if os.path.exists(path):
            print(f"    ✓  {filename}  ({os.path.getsize(path):,} bytes)")
        else:
            print(f"    ✗  {filename}  MISSING")

    print()


if __name__ == "__main__":
    generate_all()
