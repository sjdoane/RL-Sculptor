"""Gzip for the few text replies that can grow to megabytes.

A list of paths, not Starlette's app-wide GZipMiddleware: that one also
compresses downloads whose exact bytes are hashed and 206 partial replies, and
it does the work on the event loop. Here every other reply is left alone and
compressing runs in a worker thread.
"""
from __future__ import annotations

import gzip
import re
from functools import lru_cache

from fastapi.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_BIG_TEXT = re.compile(
    r"/projects/[^/]+/"
    r"(kg/graph\.html|kg/techniques|kg/papers"
    r"|worlds/scene|worlds/author/preview)")

#: Below this a reply fits in a few packets and gzip gains nothing.
_MIN_BYTES = 10_000


@lru_cache(maxsize=1)
def _gzip(reply: bytes) -> bytes:
    """Level 1: most of the gain for a third of level 3's time. The last reply
    is kept, so opening the same scene or graph again costs nothing."""
    return gzip.compress(reply, 1, mtime=0)


class GzipBigReplies:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send,
    ) -> None:
        if scope["type"] != "http" or not _BIG_TEXT.fullmatch(scope["path"]):
            await self.app(scope, receive, send)
            return

        accepts = "gzip" in Headers(scope=scope).get("accept-encoding", "")
        start: Message | None = None  # held back until the body is complete
        body = bytearray()

        async def send_gzip(message: Message) -> None:
            nonlocal start
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.add_vary_header("Accept-Encoding")
                if accepts and message["status"] == 200:
                    start = message
                    return
            elif start is not None:
                body.extend(message["body"])
                if message.get("more_body"):
                    return
                headers = MutableHeaders(scope=start)
                reply = bytes(body)
                # A body cut short keeps its length header, so that the
                # client still sees it as broken.
                if _MIN_BYTES <= len(reply) == int(headers["content-length"]):
                    reply = await run_in_threadpool(_gzip, reply)
                    headers["content-encoding"] = "gzip"
                    headers["content-length"] = str(len(reply))
                    # These two describe the uncompressed file.
                    del headers["etag"]
                    del headers["accept-ranges"]
                await send(start)
                message = {"type": "http.response.body", "body": reply}
            await send(message)

        await self.app(scope, receive, send_gzip)
