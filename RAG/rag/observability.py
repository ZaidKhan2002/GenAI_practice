"""Request IDs, request logging and a safe fallback for unexpected errors."""

import logging
import time
import uuid
from contextvars import ContextVar

from fastapi.responses import JSONResponse
from rag.metrics import record_request

request_id_var = ContextVar("request_id", default="-")
logger = logging.getLogger("rag.requests")


class RequestIdFilter(logging.Filter):
    """Add the current request ID to every log line."""

    def filter(self, record):
        record.request_id = request_id_var.get()
        return True


def setup_logging(debug=False):
    """Our "rag.*" loggers are verbose; libraries stay at WARNING."""

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s",
        force=True,
    )

    for handler in logging.getLogger().handlers:
        handler.addFilter(RequestIdFilter())

    logging.getLogger("rag").setLevel(logging.DEBUG if debug else logging.INFO)


class LogRequests:
    """Log one line per request and return its ID in X-Request-ID."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        request_id = uuid.uuid4().hex[:12]
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        status = None

        async def send_with_id(message):
            nonlocal status

            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-request-id", request_id.encode()),
                ]

            await send(message)

        try:
            await self.app(scope, receive, send_with_id)

        except Exception as error:
            # The message can contain request data, so details are debug only
            logger.error("unhandled error (%s)", type(error).__name__)
            logger.debug("unhandled error detail", exc_info=True)

            if status is not None:   # response already started
                raise

            reply = JSONResponse(
                {"detail": "Internal server error"}, status_code=500
            )
            await reply(scope, receive, send_with_id)

        finally:
            # Successful health checks run every few seconds: keep them quiet
            quiet = scope["path"] in ("/health", "/ready") and status == 200

            logger.log(
                logging.DEBUG if quiet else logging.INFO,
                "method=%s path=%r status=%s duration_ms=%.0f",
                scope["method"],
                scope["path"],
                status,
                (time.perf_counter() - start) * 1000,
            )
            record_request(
                scope["path"], status, (time.perf_counter() - start) * 1000
            )
            request_id_var.reset(token)