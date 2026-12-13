"""Citation outcomes and clearly defined textual proxies."""
import re
from .data import CITE


def extract_answer(transcript):
    matches = list(re.finditer(r"<answer>(.*?)</answer>", transcript, re.S))
    return matches[-1].group(1).strip() if matches else None


def citation_metrics(answer, unit, exposed_ids=()):
    citations = list(CITE.finditer(answer))
    known = {i for c in unit["candidates"] for i in c["citation_ids"]}
    exposed_ids = set(exposed_ids)
    ids_for = lambda m: {x.strip() for x in m.group(1).split(",") if x.strip()}
    cited_ids = set().union(*(ids_for(m) for m in citations)) if citations else set()
    # This is citation-attached text length, not an LLM judgement of discussion.
    paper_outcomes = []
    for candidate in unit["candidates"]:
        ids = set(candidate["citation_ids"])
        matched = [m for m in citations if ids_for(m) & ids]
        first = min((m.start() for m in matched), default=None)
        paper_outcomes.append({"paper_id": candidate["paper_id"],
                               "cited": bool(matched),
                               "exposed": bool(ids & exposed_ids),
                               "first_citation_character": first,
                               "first_citation_word": len(re.findall(r"\b\w+\b", re.sub(r"<[^>]+>", "", answer[:first]))) if first is not None else None,
                               "citation_attached_words": sum(len(re.findall(r"\b\w+\b", m.group(2))) for m in matched),
                               "citation_count": len(matched)})
    return {"paper_outcomes": paper_outcomes,
            "unresolved_citation_ids": sorted(cited_ids - known),
            "unexposed_citation_ids": sorted((cited_ids & known) - exposed_ids),
            "answer_words": len(re.findall(r"\b\w+\b", re.sub(r"<[^>]+>", "", answer)))}
