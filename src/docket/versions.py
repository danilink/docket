"""Which version of the extractor made each decision (lesson 11.3).

A decision depends on more than the model's name: on the prompt, the examples, the schema of the
tool and the kind of extractor. Changing any of them changes how Docket reads, as chapters 3 and
5 measured, so a record that only says "lfm3" cannot tell two weeks apart when only the prompt
changed. The version is a short hash of all of it, the same idea as the run config of lesson
5.3: two decisions with the same version were made by the same reader.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

from docket import llm
from docket.runs import text_digest
from docket.training_data import FINETUNED_PROMPT


@dataclass(frozen=True, slots=True)
class ExtractorVersion:
    kind: str
    model: str
    parts: Mapping[str, str]
    """The digest of each text the extractor sends besides the document."""

    @property
    def id(self) -> str:
        """12 hex characters that change when the kind, the model or any part changes."""
        content = json.dumps(
            {"kind": self.kind, "model": self.model, "parts": dict(sorted(self.parts.items()))},
            sort_keys=True,
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def extractor_parts(kind: str) -> dict[str, str]:
    """What each kind of extractor sends besides the document, digested."""
    match kind:
        case "tool":
            return {
                "prompt": text_digest(llm.TOOL_EXTRACTION_PROMPT),
                "tool": text_digest(json.dumps(llm.DELIVERY_NOTE_TOOL, sort_keys=True)),
            }
        case "llm":
            examples = json.dumps([[item.document, item.reply] for item in llm.EXTRACTION_EXAMPLES])
            return {
                "prompt": text_digest(llm.EXTRACTION_PROMPT),
                "examples": text_digest(examples),
                "stop": text_digest(json.dumps(list(llm.EXTRACTION_STOP))),
            }
        case "finetuned":
            return {"prompt": text_digest(FINETUNED_PROMPT)}
        case _:
            return {}


def extractor_version(kind: str, model: str) -> ExtractorVersion:
    return ExtractorVersion(kind, model, extractor_parts(kind))
