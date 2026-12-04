"""Safe parsing of explicit multiple-choice answers."""

import re


def normalize_answer(value: str) -> str:
    """Accept explicit answers, never an arbitrary letter in English prose."""
    text = str(value).strip()
    direct = re.fullmatch(r"\(?\s*([A-Da-d])\s*\)?[\s.,:;-]*", text)
    if direct:
        return direct.group(1).upper()
    labelled_only = re.fullmatch(
        r"(?i:(?:the\s+)?(?:(?:final|best|correct)\s+)?(?:option|choice|answer)"
        r"(?:\s+is)?)\s*[:=]?\s*\(?\s*([A-Da-d])\s*\)?[\s.,:;-]*", text
    )
    if labelled_only:
        return labelled_only.group(1).upper()

    candidates = []
    patterns = (
        r"\b(?i:(?:FINAL|BEST|CORRECT)\s+(?:ANSWER|OPTION|CHOICE)"
        r"(?:'S\s+LETTER)?\s*(?:IS\s*:?|[:=])?)\s*\**\s*\(?\s*([A-D])\b\s*\)?\s*\**",
        r"\b(?i:(?:ANSWER|OPTION|CHOICE)(?:'S\s+LETTER)?\s*"
        r"(?:IS\s*:?|[:=]))\s*\**\s*\(?\s*([A-D])\b\s*\)?\s*\**",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            ambiguous = re.match(r"\s*(?i:or|and|/|,)\s*\(?[A-D]\b", text[match.end():])
            candidates.append((match.start(1), "" if ambiguous else match.group(1)))

    last_line = next((line for line in reversed(text.splitlines()) if line.strip()), "")
    offset = text.rfind(last_line)
    formatted = re.fullmatch(
        r"\s*\**\s*(?:\(\s*([A-D])\s*\)|\[\s*([A-D])\s*\]|([A-D])\s*[.):\-])"
        r"\s*\**(?:\s+.+)?\s*", last_line,
    )
    if formatted:
        # A list of all options is not a final answer declaration.
        option_lines = re.findall(r"(?m)^\s*\(?([A-D])[.)]\s+", text)
        if option_lines != list("ABCD"):
            group = next(i for i in range(1, 4) if formatted.group(i))
            tail = last_line[formatted.end(group):].lstrip(")]*. :-")
            ambiguous = re.match(r"(?i:or|and|/)\s*\(?[A-D]\b", tail)
            candidates.append((offset, "" if ambiguous else formatted.group(group)))
    else:
        bare = re.fullmatch(r"\s*\**\s*([A-D])\s*\**[.,:]?\s*", last_line)
        if bare:
            candidates.append((offset, bare.group(1)))
        elif re.fullmatch(r"\s*[A-D]\s*(?i:or|and|/)\s*[A-D][.!]?\s*", last_line):
            candidates.append((offset, ""))
    return max(candidates, key=lambda item: item[0])[1] if candidates else ""
