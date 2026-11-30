"""Document ordering metrics on labeled, visible pages."""
from collections import Counter, defaultdict
from itertools import combinations, pairwise
import math


def _spearman(ranks):
    """Pearson correlation of predicted positions and average reference ranks."""
    average_ranks = {}
    position = 0
    for rank, count in sorted(Counter(ranks).items()):
        average_ranks[rank] = position + (count - 1) / 2
        position += count
    center = (len(ranks) - 1) / 2
    predicted = [index - center for index in range(len(ranks))]
    actual = [average_ranks[rank] - center for rank in ranks]
    denominator = math.sqrt(sum(value**2 for value in predicted) * sum(value**2 for value in actual))
    return sum(left * right for left, right in zip(predicted, actual, strict=True)) / denominator


def _summarize(rows):
    counts = Counter()
    for ranks in rows:
        if not ranks:
            continue
        counts["documents"] += 1
        counts["exact"] += ranks == sorted(ranks)
        counts["first"] += ranks[0] == min(ranks)
        counts["last"] += ranks[-1] == max(ranks)
        if len(set(ranks)) > 1:
            counts["spearman"] += _spearman(ranks)
            counts["spearman_count"] += 1
        for left, right in combinations(ranks, 2):
            if left == right:
                counts["tied"] += 1
            else:
                counts["pairs"] += 1
                counts["correct"] += left < right
        visible_ranks = set(ranks)
        counts["adjacent"] += sum(rank + 1 in visible_ranks for rank in visible_ranks)
        counts["adjacent_correct"] += len({left for left, right in pairwise(ranks) if right == left + 1})

    pairs = counts["pairs"]
    documents = counts["documents"]
    tau_denominator = math.sqrt(pairs * (pairs + counts["tied"]))
    return {
        "pairwise_accuracy": counts["correct"] / (pairs or 1),
        "kendall_tau": (2 * counts["correct"] - pairs) / (tau_denominator or 1),
        "spearman_rho": counts["spearman"] / (counts["spearman_count"] or 1),
        "adjacency_accuracy": counts["adjacent_correct"] / (counts["adjacent"] or 1),
        "first_page_accuracy": counts["first"] / (documents or 1),
        "last_page_accuracy": counts["last"] / (documents or 1),
        "exact_sequence_match": counts["exact"] / (documents or 1),
        "pair_count": float(pairs),
        "tied_pair_count": float(counts["tied"]),
        "document_count": float(documents),
        "spearman_document_count": float(counts["spearman_count"]),
        "adjacent_pair_count": float(counts["adjacent"]),
    }


def metrics(predictions, batch):
    """Measure order globally and by visible document length.

    Pairwise scores use comparable labeled pairs. Spearman averages across
    documents with nonconstant references. Adjacency counts recovered directed
    consecutive-rank links, once per rank transition. Exact and endpoint scores
    use labeled pages and accept ties.
    """
    documents = []
    by_length = defaultdict(list)
    for prediction, mask, ranks in zip(
        predictions, batch["page_mask"].tolist(), batch["ranks"].tolist(), strict=True
    ):
        visible = {index for index, keep in enumerate(mask) if keep}
        ordered = prediction["permutation"]
        if len(ordered) != len(visible) or set(ordered) != visible:
            raise ValueError("Predicted order must contain each real page exactly once")
        ranked = [ranks[index] for index in ordered if ranks[index] >= 0]
        documents.append(ranked)
        by_length[len(visible)].append(ranked)
    scores = _summarize(documents)
    for length, group in sorted(by_length.items()):
        scores.update({f"length_{length}_{key}": value for key, value in _summarize(group).items()})
    return scores
