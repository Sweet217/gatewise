"""python -m gateway  (GATEWISE_HOST, default 127.0.0.1; GATEWISE_PORT, default 8000; GATEWISE_LOG_BODIES=1 to keep
prompts and answers in the call log). Every other setting is in gateway/config.py and the README."""

import logging
import os

from waitress import serve

from .app import create_app, thread_warning
from .config import from_env

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = from_env()
    app = create_app(cfg, log_bodies=os.environ.get("GATEWISE_LOG_BODIES") == "1")
    warning = thread_warning(cfg)
    if warning:
        logging.getLogger("gatewise").warning(warning)
    # channel_request_lookahead=1 lets the app see a client that hung up (waitress.client_disconnected), so no
    # fallback is started for nobody. Waitress's own body limit sits 64 KiB above Flask's. A body less than 64 KiB
    # over GATEWISE_MAX_BODY_BYTES gets the gateway's JSON 413 and a call log line; a larger one is refused by waitress
    # with a plain-text 413 before the gateway sees it, so it is not logged or counted.
    serve(app, host=os.environ.get("GATEWISE_HOST", "127.0.0.1"), port=int(os.environ.get("GATEWISE_PORT", "8000")),
          threads=cfg.threads, channel_request_lookahead=1, max_request_body_size=cfg.max_body_bytes + 65_536)
