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


class CachingExtractor:
    """An `Extractor` that answers a text it has read before with the reply it got then.

    Only replies are kept, never failures: a model that was down must be asked again. The oldest
    reply goes when there are `capacity` of them. `replies` can be shared between caches; the
    version in the key keeps the replies of one model or prompt away from another.
    """

    def __init__(
        self,
        inner: Extractor,
        version: str,
        *,
        capacity: int = 1000,
        replies: OrderedDict[str, str] | None = None,
    ) -> None:
        self.inner = inner
        self.version = version
        self.capacity = capacity
        self.replies: OrderedDict[str, str] = OrderedDict() if replies is None else replies

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.version}\0{text}".encode()).hexdigest()

    async def __call__(self, text: str) -> str | CallFailure:
        key = self._key(text)
        kept = self.replies.get(key)
        if kept is not None:
            self.replies.move_to_end(key)
            return kept
        reply = await self.inner(text)
        if isinstance(reply, str):
            self.replies[key] = reply
            if len(self.replies) > self.capacity:
                self.replies.popitem(last=False)
        return reply
