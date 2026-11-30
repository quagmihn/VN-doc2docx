"""Case-sensitive OCR metrics with NFC and corpus-level aggregation."""

from collections import Counter
import re
import unicodedata


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _base(char: str) -> str:
    return "".join(part for part in unicodedata.normalize("NFD", char) if not unicodedata.combining(part))


def _align(reference, prediction):
    """Return minimum-edit pairs, favoring diagonal alignment on ties."""
    distance = [list(range(len(prediction) + 1))]
    for i, left in enumerate(reference, 1):
        row = [i]
        for j, right in enumerate(prediction, 1):
            row.append(min(distance[i - 1][j] + 1, row[j - 1] + 1, distance[i - 1][j - 1] + (left != right)))
        distance.append(row)
    pairs = []
    i, j = len(reference), len(prediction)
    while i or j:
        if i and j and distance[i][j] == distance[i - 1][j - 1] + (reference[i - 1] != prediction[j - 1]):
            pairs.append((reference[i - 1], prediction[j - 1]))
            i, j = i - 1, j - 1
        elif i and distance[i][j] == distance[i - 1][j] + 1:
            pairs.append((reference[i - 1], None))
            i -= 1
        else:
            pairs.append((None, prediction[j - 1]))
            j -= 1
    return reversed(pairs)


def _inputs(predictions, batch):
    texts = batch["texts"]
    handwritten = batch.get("handwritten", [False] * len(texts))
    if len(predictions) != len(texts) or len(handwritten) != len(texts):
        raise ValueError("OCR metrics require one prediction and script label per reference")
    for reference, prediction, is_handwritten in zip(texts, predictions, handwritten, strict=True):
        yield normalize(reference), normalize(prediction["text"]), bool(is_handwritten)


def _is_diacritic_confusion(left, right):
    return left != right and _base(left) == _base(right)


def diacritic_confusions(predictions, batch) -> dict[str, int]:
    counts = Counter()
    for reference, prediction, _ in _inputs(predictions, batch):
        for left, right in _align(reference, prediction):
            if left is not None and right is not None and _is_diacritic_confusion(left, right):
                counts[f"{left}→{right}"] += 1
    return dict(sorted(counts.items()))


def character_confusions(predictions, batch):
    counts = Counter()
    for reference, prediction, _ in _inputs(predictions, batch):
        for left, right in _align(reference, prediction):
            if left != right:
                counts[f"{'∅' if left is None else left}→{'∅' if right is None else right}"] += 1
    return dict(sorted(counts.items()))


def _counts(reference, prediction):
    result = Counter(
        characters=len(reference),
        words=len(reference.split()),
        samples=1,
        exact=int(reference == prediction),
    )
    for left, right in _align(reference, prediction):
        result["character_errors"] += left != right
        if left is not None and right is not None and _base(left) == _base(right):
            if left != _base(left) or right != _base(right):
                result["diacritic_opportunities"] += 1
                result["diacritic_errors"] += left != right
    result["word_errors"] = sum(left != right for left, right in _align(reference.split(), prediction.split()))
    numbers = [re.findall(r"\d+(?:[.,:/\-]\d+)*", text) for text in (reference, prediction)]
    for left, right in _align(*numbers):
        result["numeric_opportunities"] += 1
        result["numeric_correct"] += left == right
    return result


def metrics(predictions, batch) -> dict[str, float]:
    """Report micro CER/WER, aligned DER, numeric token accuracy and exact match.

    DER conditions on pairs sharing a base letter with a mark on either side.
    Numeric accuracy includes inserted numeric tokens in the denominator.
    Empty denominators use one. CER keeps spaces and WER splits on whitespace.
    """
    totals = {name: Counter() for name in ("", "printed_", "handwritten_")}
    for reference, prediction, handwritten in _inputs(predictions, batch):
        counts = _counts(reference, prediction)
        totals[""].update(counts)
        totals["handwritten_" if handwritten else "printed_"].update(counts)

    result = {}
    for prefix, count in totals.items():
        for name, numerator, denominator in (
            ("cer", "character_errors", "characters"),
            ("wer", "word_errors", "words"),
            ("der", "diacritic_errors", "diacritic_opportunities"),
            ("numeric_accuracy", "numeric_correct", "numeric_opportunities"),
            ("exact_match", "exact", "samples"),
        ):
            result[prefix + name] = count[numerator] / max(1, count[denominator])
        result[prefix + "samples"] = float(count["samples"])
    return result
