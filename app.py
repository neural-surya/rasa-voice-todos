"""
Entry point for the Voice Todo Flask application.

Usage
-----
    python app.py                      # default: port 5000, debug mode
    PORT=8080 python app.py            # custom port

Environment Variables
---------------------
    RASA_URL         RASA server base URL  (default: http://localhost:5005)
    USE_FALLBACK_NLP Set to 'true' to skip RASA and use regex NLP
    PORT             Port to listen on     (default: 5000)
"""

import os
from app import create_app

flask_app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"

    print("=" * 60)
    print("  Voice Todo App")
    print(f"  Listening on  http://localhost:{port}")
    print(f"  RASA URL      {os.environ.get('RASA_URL', 'http://localhost:5005')}")
    print(f"  Fallback NLP  {os.environ.get('USE_FALLBACK_NLP', 'false')}")
    print("=" * 60)
    print("  Endpoints:")
    print(f"    POST http://localhost:{port}/api/voice-command")
    print(f"    POST http://localhost:{port}/api/text-command")
    print(f"    GET  http://localhost:{port}/api/todos")
    print("=" * 60)

    flask_app.run(host="0.0.0.0", port=port, debug=debug)
