"""Frozen prompt panel, depth grid and machine scoring rubric. No model dependencies."""
import re
import unicodedata


SEEDS = (17, 29, 43)
GRID = {
    "ouro": (1, 2, 3, 4, 6, 8, 16, 32),
    "huginn": (1, 4, 8, 16, 32, 64, 128),
    "qwen": (1, 2, 4, 8),
}
TRACE_DEPTH = {"ouro": 128, "huginn": 128, "qwen": 8}
MAX_NEW_TOKENS = 8

# Short clozes suit base checkpoints. No trailing space or chat template.
# Aliases are fixed before inference. First alias is the canonical answer key.
_ITEMS = [
    ("F01", "The capital of France is", ("Paris",)),
    ("F02", "The capital of Japan is", ("Tokyo", "Tokio")),
    ("F03", "The capital of Italy is", ("Rome", "Roma")),
    ("F04", "The chemical symbol for gold is", ("Au",)),
    ("F05", "The chemical symbol for oxygen is", ("O",)),
    ("F06", "The largest planet in our solar system is", ("Jupiter",)),
    ("F07", "The planet closest to the Sun is", ("Mercury",)),
    ("F08", "The first month of the Gregorian calendar is", ("January",)),
    ("F09", "The day immediately after Tuesday is", ("Wednesday",)),
    ("F10", "The opposite of north on a compass is", ("south",)),
    ("A01", "7 + 5 =", ("12", "twelve")),
    ("A02", "9 + 8 =", ("17", "seventeen")),
    ("A03", "12 + 7 =", ("19", "nineteen")),
    ("A04", "16 - 9 =", ("7", "seven")),
    ("A05", "20 - 6 =", ("14", "fourteen")),
    ("A06", "13 - 5 =", ("8", "eight")),
    ("A07", "6 × 7 =", ("42", "forty-two", "forty two")),
    ("A08", "8 × 3 =", ("24", "twenty-four", "twenty four")),
    ("A09", "18 ÷ 3 =", ("6", "six")),
    ("A10", "20 ÷ 4 =", ("5", "five")),
]
PROMPTS = {key: {"text": text, "aliases": aliases} for key, text, aliases in _ITEMS}

# Numeric boundaries keep "12.5", "12/7" and "120" from scoring as "12".
# Words include Unicode letters and any attached digits (e.g., O2).
_UNIT = re.compile(r"[+-]?\d+(?:[.,/]\d+)*[\w]*|[^\W\d_]\w*|[^\s]", re.UNICODE)


def classify(prompt_id, text):
    """Return a mutually exclusive surface label and first answer-unit key.

    Take the first output line. Ignore leading quote/Markdown delimiters.
    Repetition has precedence over correctness; the answer key survives either
    label. Wrong means lexically legible and unmatched, not judged grammatical.
    """
    line = unicodedata.normalize("NFKC", text.split("\n", 1)[0]).strip()
    line = line.lstrip("*_`'\u2018\u2019\u201c\u201d\" ").lstrip()
    units = _UNIT.findall(line.replace("−", "-"))
    aliases = PROMPTS[prompt_id]["aliases"]
    # Chemical symbols are case sensitive. Other answers use case-insensitive keys.
    is_symbol = prompt_id in {"F04", "F05"}
    comparable = units if is_symbol else [unit.casefold() for unit in units]
    matched = False
    for alias in aliases:
        expected = _UNIT.findall(alias if is_symbol else alias.casefold())
        if comparable[:len(expected)] == expected:
            matched = True
            break
    canonical = aliases[0] if is_symbol else aliases[0].casefold()
    answer_key = canonical if matched else (comparable[0] if comparable else "")
    units = [unit.casefold() for unit in units]
    for width in (1, 2, 3):
        for start in range(len(units) - 3 * width + 1):
            group = units[start:start + width]
            # Count three identical phrases or six punctuation units. A lone
            # ellipsis after a valid answer should not count as model collapse.
            copies = 3 if any(c.isalnum() for unit in group for c in unit) else max(3, 6 // width)
            if group * copies == units[start:start + copies * width]:
                return "repetitive", answer_key
    if matched:
        return "correct", answer_key
    if units and any(c.isalnum() for c in units[0]) and "\ufffd" not in line:
        return "wrong", answer_key
    return "broken", answer_key
