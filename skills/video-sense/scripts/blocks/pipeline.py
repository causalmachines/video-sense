"""Which blocks run for a given persona and question.

Claude, acting as the router, writes a "pipeline" object in the plan. Anything it leaves out gets a
default from the persona and intent. The result is an effective persona (index settings) plus flags.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from . import personas

# How hard the redundancy filter removes frames: the patch difference (0-255) a frame must exceed to survive.
DEDUP = {"off": -1.0, "light": 4.0, "medium": 8.0, "strict": 16.0}
RESIZE = ("auto", "text_safe", "small", "full")


@dataclass(frozen=True)
class Pipeline:
    persona: personas.Persona     # index settings after the router's choices
    dedup: str                    # "default" or a DEDUP key
    resize: str
    segment: bool
    match: bool                   # SigLIP frame-query matching
    notes: tuple = ()

    def describe(self) -> str:
        return (f"dedup={self.dedup} · resize={self.resize} · segment={'mobilenet' if self.segment else 'fixed windows'}"
                f" · match={'siglip' if self.match else 'off'}")


def build(persona: personas.Persona, raw, intents: list[str], needs_match: set[str]) -> Pipeline:
    """raw: the plan's "pipeline" value (any type). intents: the plan's intent, or those of its sub-plans."""
    raw = raw if isinstance(raw, dict) else {}
    notes: list[str] = []

    dedup = raw.get("dedup", "default")
    if dedup != "default" and dedup not in DEDUP:
        notes.append(f"pipeline: unknown dedup {dedup!r}, used default")
        dedup = "default"
    resize = raw.get("resize", "auto")
    if resize not in RESIZE:
        notes.append(f"pipeline: unknown resize {resize!r}, used auto")
        resize = "auto"
    segment = raw.get("segment", True) is not False

    # Matching is needed only when a normal strategy has to find something described by a probe.
    required = any(i in needs_match and i not in persona.own_intents for i in intents)
    match = raw.get("match", required) is True
    if required and not match:
        match = True
        notes.append("pipeline: match kept on, this intent cannot find its frames without it")

    effective = replace(persona, segment=segment,
                        diff_thr=persona.diff_thr if dedup == "default" else DEDUP[dedup],
                        text_check=resize == "text_safe" or (resize == "auto" and persona.text_check))
    return Pipeline(effective, dedup, resize, segment, match, tuple(notes))
