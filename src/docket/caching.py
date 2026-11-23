"""Not paying twice for the same thing (lesson 6.3).

Two kinds of cache. A provider's prompt cache keeps the work done on the beginning of a request
and reuses it when the next one starts the same way, byte for byte: it only works if everything
that does not change goes first, and the document last. `first_difference` says where two
requests stop being the same, so a test can keep it that way.

The local server of the course has no such cache (lesson 6.3 measured it). What it does have is
the same reply for the same input (lesson 5.5), and so a reply cache: a document read before is
answered with the reply it got then, without a call. Its key carries a version, everything that
changes the reply besides the document: model, instructions, schema.
"""

import hashlib
from collections import OrderedDict
from collections.abc import Mapping
from typing import cast

from docket.extraction import Extractor
from docket.images import Image
from docket.intake import ImageReader
from docket.llm import CallFailure


def _messages(body: Mapping[str, object]) -> list[object]:
    value = body.get("messages")
    return cast("list[object]", value) if isinstance(value, list) else []


def first_difference(first: Mapping[str, object], second: Mapping[str, object]) -> str | None:
    """Where two request bodies stop being the same, in the order a provider renders them:
    model, tools, system, then each message. None if they are the same."""
    for key in ("model", "tools", "system"):
        if first.get(key) != second.get(key):
            return key
    before, after = _messages(first), _messages(second)
    for position, (one, other) in enumerate(zip(before, after, strict=False)):
        if one != other:
            return f"messages[{position}]"
    if len(before) != len(after):
        return f"messages[{min(len(before), len(after))}]"
    return None


class Replies:
    """Replies kept by a key, the oldest going first when there are `capacity` of them."""

    def __init__(self, capacity: int = 1000) -> None:
        self.capacity = capacity
        self._kept: OrderedDict[str, str] = OrderedDict()

    def get(self, key: str) -> str | None:
        kept = self._kept.get(key)
        if kept is not None:
            self._kept.move_to_end(key)
        return kept

    def keep(self, key: str, reply: str) -> None:
        self._kept[key] = reply
        if len(self._kept) > self.capacity:
            self._kept.popitem(last=False)


def _key(version: str, *parts: bytes) -> str:
    digest = hashlib.sha256(version.encode())
    for part in parts:
        digest.update(b"\0" + part)
    return digest.hexdigest()


class CachingExtractor:
    """An `Extractor` that answers a text it has read before with the reply it got then.

    Only replies are kept, never failures: a model that was down must be asked again. `replies`
    can be shared between caches; the version in the key keeps the replies of one model or
    prompt away from another.
    """

    def __init__(
        self,
        inner: Extractor,
        version: str,
        *,
        capacity: int = 1000,
        replies: Replies | None = None,
    ) -> None:
        self.inner = inner
        self.version = version
        self.replies = Replies(capacity) if replies is None else replies

    async def __call__(self, text: str) -> str | CallFailure:
        key = _key(self.version, text.encode())
        kept = self.replies.get(key)
        if kept is not None:
            return kept
        reply = await self.inner(text)
        if isinstance(reply, str):
            self.replies.keep(key, reply)
        return reply


class CachingImageReader:
    """An `ImageReader` that answers an image it has read before with the reply it got then
    (lesson 6.3 exercise). The key is the image's bytes and type: the same pixels sent again."""

    def __init__(self, inner: ImageReader, version: str, *, capacity: int = 1000) -> None:
        self.inner = inner
        self.version = version
        self.replies = Replies(capacity)

    async def read_image(self, image: Image) -> str | CallFailure:
        key = _key(self.version, image.media_type.encode(), image.data)
        kept = self.replies.get(key)
        if kept is not None:
            return kept
        reply = await self.inner.read_image(image)
        if isinstance(reply, str):
            self.replies.keep(key, reply)
        return reply
