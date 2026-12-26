"""python -m gateway  (GATEWISE_PORT, default 8000; GATEWISE_LOG_BODIES=1 to keep prompts and answers in the call log)."""

import os

from waitress import serve

from .app import create_app

if __name__ == "__main__":
    app = create_app(log_bodies=os.environ.get("GATEWISE_LOG_BODIES") == "1")
    serve(app, host=os.environ.get("GATEWISE_HOST", "127.0.0.1"), port=int(os.environ.get("GATEWISE_PORT", "8000")),
          threads=int(os.environ.get("GATEWISE_THREADS", "8")))
