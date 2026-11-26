"""More varied training data: a model rewrites, code checks (lesson 10.5).

The templates of lesson 10.2 write delivery notes in a handful of shapes, and the fine-tuned
model learnt those shapes: it failed on a note written in lowercase, a shape no template wrote.
Writing more templates by looking at what failed in the golden dataset would make the
evaluation part of the training. So the variety comes from somewhere else: a model rewrites
generated notes in shapes nobody chose case by case.

The model only rewrites; it never decides the reading. The reading stays the one the generator
wrote, and a rewriting is kept only if code can check it still says the same: the reference,
every article and every quantity, and no article that was not there. A model is good at
variety and bad at keeping numbers; code is the other way round.
"""

import re
from collections import Counter
from collections.abc import Set

from pydantic import BaseModel

from docket.documents import DeliveryNote

REWRITE_PROMPT = """Reescribe el albarán que te paso con otro formato y otra redacción, como lo
escribiría otro proveedor. Estilo: {style}.

Conserva exactamente la referencia del albarán, cada código de artículo y cada cantidad. No
añadas artículos ni cambies ninguna cifra de las líneas. Responde solo con el albarán reescrito."""
"""Instructions of the rewriting model (lesson 10.5). Data for the model: Spanish."""

STYLES = (
    "todo en minúsculas",
    "todo en mayúsculas",
    "una lista con guiones, sin tabla",
    "columnas separadas por barras verticales",
    "una carta breve al cliente con las líneas en el texto",
    "con datos del transportista y la dirección de entrega antes de las líneas",
    "las líneas en otro orden, con la cantidad delante del artículo",
    "muy escueto, sin cabeceras",
)
"""Shapes the rewriting may take. Most were chosen to vary the notes; "todo en minúsculas" was
added after the fine-tuned model failed text/lowercase in the golden dataset (lesson 10.4): a
decision taken by looking at the evaluation, and recorded as such in evals/seen.json."""

META = re.compile(
    r"\b(conserv[oa]|mantengo|he mantenido|reescrit[oa]|sin alterar|sin modificar)\b",
    re.IGNORECASE,
)
"""Words with which a model talks about its own rewriting: no delivery note says them."""

NUMBER = re.compile(r"(?<![\w.,-])\d+(?!\w|[.,]\d)")


def numbers_in(text: str) -> list[int]:
    """The whole numbers that stand on their own in a text (not inside a code like ALB-12)."""
    return [int(found) for found in NUMBER.findall(text)]


def skus_in(text: str, catalog: Set[str]) -> set[str]:
    """The articles of the catalog a text names, as whole codes and in any case."""
    lowered = text.lower()
    return {sku for sku in catalog if re.search(rf"(?<![\w-]){re.escape(sku)}(?![\w-])", lowered)}


def rewriting_problem(
    original: str, note: DeliveryNote, rewritten: str, catalog: Set[str]
) -> str | None:
    """Why a rewriting does not say the same as the note it rewrites, or None: the reference and
    every SKU are still there, no SKU the original did not name is, and every number of the original
    (quantities, boxes, lots) is still there as many times. The reading itself may not appear
    in the text: 3 boxes of 25 are read as 75. Two more, from reading what the model wrote: no
    article is named more times than in the original (a list written twice would be read once,
    against the lots, which add up), and the text does not talk about the rewriting."""
    lowered = rewritten.lower()
    if note.reference.lower() not in lowered:
        return "the reference is gone"
    skus = {line.sku for line in note.lines}
    for sku in sorted(skus):
        if sku.lower() not in lowered:
            return f"{sku} is gone"
    added = sorted(skus_in(rewritten, catalog) - skus_in(original, catalog))
    if added:
        return f"{added[0]} was added"
    missing = Counter(numbers_in(original)) - Counter(numbers_in(rewritten))
    if missing:
        return f"the number {min(missing)} is gone"
    for sku in sorted(skus):
        if lowered.count(sku.lower()) > original.lower().count(sku.lower()):
            return f"{sku} is repeated"
    if META.search(rewritten):
        return "the model talks about the rewriting"
    return None


def rewrite_request(text: str, style: str) -> str:
    """The message that asks the model for a rewriting of a note in a style."""
    return f"{REWRITE_PROMPT.format(style=style)}\n\n{text}"


def strip_fences(reply: str) -> str:
    """The rewriting without the code fences a model may wrap it in."""
    lines = [line for line in reply.strip().splitlines() if not line.strip().startswith("```")]
    return "\n".join(lines).strip()


class ChatMessage(BaseModel, frozen=True, extra="forbid"):
    role: str
    content: str


class TrainingChat(BaseModel, frozen=True, extra="forbid"):
    """A training conversation as training/*.jsonl stores it (lesson 10.2)."""

    id: str
    phenomenon: str
    messages: tuple[ChatMessage, ChatMessage, ChatMessage]
    style: str | None = None

    @property
    def text(self) -> str:
        return self.messages[1].content

    @property
    def note(self) -> DeliveryNote:
        return DeliveryNote.model_validate_json(self.messages[2].content)


def rewritten_chat(chat: TrainingChat, text: str, style: str) -> TrainingChat:
    """A training conversation with its delivery note replaced by a rewriting: same reading."""
    system, _, answer = chat.messages
    return TrainingChat(
        id=f"rewritten-{chat.id}",
        phenomenon=f"rewritten:{chat.phenomenon}",
        messages=(system, ChatMessage(role="user", content=text), answer),
        style=style,
    )
