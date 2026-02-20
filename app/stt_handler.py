"""
Speech-to-Text handler using the SpeechRecognition library.

Primary engine : Google Web Speech API (free, requires internet).
The recognizer accepts standard .wav files.
"""
import os
import speech_recognition as sr


def transcribe_audio(file_path: str) -> dict:
    """
    Convert a .wav audio file to text.

    Args:
        file_path: Absolute path to a WAV audio file.

    Returns:
        {
            "success": bool,
            "text":    str | None,   # lowercase transcription
            "error":   str | None
        }
    """
    if not os.path.exists(file_path):
        return {"success": False, "text": None, "error": f"File not found: {file_path}"}

    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300        # works well for clean gTTS audio
    recognizer.dynamic_energy_threshold = True

    try:
        with sr.AudioFile(file_path) as source:
            # Brief ambient-noise calibration (0.2 s) for consistent results
            recognizer.adjust_for_ambient_noise(source, duration=0.2)
            audio_data = recognizer.record(source)

        # Google Web Speech API (free tier, no credentials needed)
        text = recognizer.recognize_google(audio_data)
        return {"success": True, "text": text.lower(), "error": None}

    except sr.UnknownValueError:
        return {
            "success": False,
            "text": None,
            "error": "Audio was unintelligible – could not transcribe",
        }
    except sr.RequestError as exc:
        return {
            "success": False,
            "text": None,
            "error": f"Google STT service error: {exc}",
        }
    except Exception as exc:
        return {
            "success": False,
            "text": None,
            "error": f"Unexpected STT error: {exc}",
        }


def transcribe_from_bytes(audio_bytes: bytes) -> dict:
    """
    Convenience wrapper that transcribes audio from an in-memory bytes object.

    Useful when the caller already has the WAV bytes (e.g., from a Flask
    request) without writing to disk first.
    """
    import io

    recognizer = sr.Recognizer()

    try:
        buf = io.BytesIO(audio_bytes)
        with sr.AudioFile(buf) as source:
            audio_data = recognizer.record(source)

        text = recognizer.recognize_google(audio_data)
        return {"success": True, "text": text.lower(), "error": None}

    except sr.UnknownValueError:
        return {"success": False, "text": None, "error": "Could not understand audio"}
    except sr.RequestError as exc:
        return {"success": False, "text": None, "error": f"STT service error: {exc}"}
    except Exception as exc:
        return {"success": False, "text": None, "error": f"Unexpected error: {exc}"}
