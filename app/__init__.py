"""
Voice Todo App - Flask Application Factory
"""
import os
from flask import Flask
from flask_cors import CORS
from .database import init_db


def create_app():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    app = Flask(
        __name__,
        template_folder=os.path.join(root, "templates"),
        static_folder=os.path.join(root, "static"),
    )
    CORS(app)

    # Initialize SQLite database
    with app.app_context():
        init_db()

    # Register blueprints
    from .routes import bp
    app.register_blueprint(bp)

    from .ui_routes import ui
    app.register_blueprint(ui)

    return app
