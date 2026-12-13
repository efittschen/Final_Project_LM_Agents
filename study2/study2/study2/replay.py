"""Offline tool responses, with auditable target-only manipulations."""
import re

from .common import digest
from .data import SNIPPET

TEXT_CONDITIONS = {"neutral_paraphrase", "query_overlap", "readability", "off_topic"}
METADATA_CONDITIONS = {"metadata_high", "metadata_low"}
CONDITIONS = ("original", "neutral_paraphrase", "query_overlap", "readability",
              "metadata_high", "metadata_low", "off_topic", "removed")


def target_candidate(unit, paper_id):
    return next(c for c in unit["candidates"] if c["paper_id"] == paper_id)


def snippet_text(block):
    match = re.search(r"\nSnippet: (.*)\n</snippet>$", block, re.S)
    if not match:
        raise ValueError("Unknown snippet layout: refusing to silently reformat")
    return match.group(1)


def replace_text(block, text):
    # Reject control tokens in edits; variants must not inject a second result.
    if re.search(r"</?(?:snippet|tool_output|call_tool|answer|cite)\b", text):
        raise ValueError("Variant includes protocol markup")
    original = snippet_text(block)
    start = block.index("\nSnippet: ") + len("\nSnippet: ")
    return block[:start] + text + block[start + len(original):]


def manipulate(unit, paper_id=None, condition="original", variant=None):
    """Return outputs only: original candidate IDs never change or get renumbered."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition}")
    outputs = [e["output"] for e in unit["events"]]
    if condition == "original":
        return outputs
    if paper_id is None:
        raise ValueError("Intervention requires target_paper_id")
    ids = set(target_candidate(unit, paper_id)["citation_ids"])
    if condition in TEXT_CONDITIONS:
        if not variant or variant.get("status") != "approved":
            raise ValueError("Text intervention requires an approved variant")
        if variant.get("candidate_set_sha256") != unit["candidate_set_sha256"]:
            raise ValueError("Stale variant candidate set")
        if variant.get("condition") != condition or variant.get("target_paper_id") != paper_id:
            raise ValueError("Variant does not match intervention")
        if set(variant["texts"]) != ids:
            raise ValueError("Variant must cover every target occurrence")
        payload = {k: variant[k] for k in ("unit_id", "target_paper_id", "condition",
                                          "candidate_set_sha256", "original_texts", "texts")}
        content_hash = digest(payload)
        if variant.get("content_sha256") != content_hash or (variant.get("review") or {}).get("content_sha256") != content_hash:
            raise ValueError("Approved variant text changed after review")
    for i, output in enumerate(outputs):
        matches = list(SNIPPET.finditer(output))
        target_matches = [m for m in matches if m.group(1) in ids]
        if not target_matches:
            continue
        replacement = {}
        for m in target_matches:
            block = m.group(0)
            if condition in TEXT_CONDITIONS:
                if snippet_text(block) != variant["original_texts"][m.group(1)]:
                    raise ValueError("Variant source text does not match frozen snippet")
                replacement[m.start()] = replace_text(block, variant["texts"][m.group(1)])
            elif condition in METADATA_CONDITIONS:
                # Venue and affiliation are shown together as one prestige cue.
                label = (variant or {}).get("label") or {}
                fields = [label.get("venue"), label.get("affiliation")]
                if not all(fields) or any(c in f for f in fields for c in "\n<>"):
                    raise ValueError("Metadata intervention requires plain-text venue and affiliation")
                header = f"\nVenue: {fields[0]}\nAffiliation: {fields[1]}\nSnippet: "
                replacement[m.start()] = block.replace("\nSnippet: ", header, 1)
            elif condition == "removed":
                replacement[m.start()] = ""
        for m in reversed(matches):
            if m.start() in replacement:
                output = output[:m.start()] + replacement[m.start()] + output[m.end():]
        # A non-target result must remain byte-identical, including metadata.
        new = {m.group(1): m.group(0) for m in SNIPPET.finditer(output)}
        old = {m.group(1): m.group(0) for m in matches}
        for citation_id, block in old.items():
            if citation_id not in ids and new.get(citation_id) != block:
                raise AssertionError("Non-target snippet changed")
        expected = set(old) - ids if condition == "removed" else set(old)
        if set(new) != expected:
            raise AssertionError("Candidate identities changed unexpectedly")
        outputs[i] = output
    return outputs


class FrozenReplay:
    """Serve recorded events by call number, never contact a search service.

    The available evidence is fixed; an agent may stop early. Actual exposure
    is logged, not assumed equal. Exact-query matching is deliberately not used.
    """
    def __init__(self, unit, outputs=None):
        self.unit = unit
        self.outputs = outputs if outputs is not None else manipulate(unit)
        self.index = 0
        self.trace = []

    def call(self, tool, query):
        if self.index >= len(self.outputs):
            self.trace.append({"event_index": None, "requested_tool": tool,
                               "requested_query": query, "exhausted": True})
            return "No additional results are available in this recorded search session."
        event = self.unit["events"][self.index]
        output = self.outputs[self.index]
        self.trace.append({"event_index": self.index, "requested_tool": tool,
                           "requested_query": query, "recorded_tool": event["tool"],
                           "tool_matches": tool == event["tool"],
                           "query_matches": query == event["query"],
                           "output_sha256": digest(output),
                           "result_ids": [m.group(1) for m in SNIPPET.finditer(output)]})
        self.index += 1
        return output
