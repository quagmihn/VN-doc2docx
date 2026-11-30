import math
import unittest

from models.model3_order import OrderModel, predict, training_loss
from evaluation.order_metrics import metrics

import torch


class OrderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.batch = {
            "images": torch.rand(2, 3, 3, 12, 12),
            "layout": torch.rand(2, 3, 8),
            "texts": [["Trang 3/3\nKết luận", "Trang 1/3\nMở đầu", "Trang 2/3\nNội dung"],
                      ["Trang 1/3\nĐề nghị", "Trang 3/3\nTrân trọng", "PAD"]],
            "page_mask": torch.tensor([[True, True, True], [True, True, False]]),
            "ranks": torch.tensor([[2, 0, 1], [0, 2, -1]]),
        }

    def test_forward_is_equivariant_and_ignores_label_values(self):
        for variant in ("baseline", "improved"):
            with self.subTest(variant=variant):
                model = OrderModel(variant).eval()
                order = [2, 0, 1]
                shuffled = {key: self.batch[key][:, order] for key in ("images", "layout", "page_mask")}
                shuffled["texts"] = [[row[index] for index in order] for row in self.batch["texts"]]
                output = model(self.batch)
                other = model(shuffled)
                torch.testing.assert_close(other["rank_scores"], output["rank_scores"][:, order])
                torch.testing.assert_close(other["pair_logits"], output["pair_logits"][:, order][:, :, order])

    def test_consistency_objective_backpropagates(self):
        model = OrderModel("improved")
        weights = dict.fromkeys(("rank", "pairwise", "adjacency", "head", "tail"), 0)
        weights["consistency"] = 1
        loss = training_loss(model, self.batch, weights=weights)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertGreater(model.semantic_pair[0].weight.grad.abs().sum().item(), 0)
        without = training_loss(model, self.batch, weights=weights, options={"consistency": False})
        self.assertEqual(without.item(), 0)

    def test_decoders_return_real_page_permutations(self):
        for decoder in ("greedy", "beam"):
            predictions = predict(OrderModel("improved"), self.batch, {"decoder": decoder})
            for prediction, size in zip(predictions, (3, 2), strict=True):
                self.assertEqual(sorted(prediction["permutation"]), list(range(size)))
                self.assertTrue(0 <= prediction["confidence"] <= 1)
                for candidate in prediction["candidates"]:
                    self.assertEqual(sorted(candidate["permutation"]), list(range(size)))
            self.assertEqual(predictions[1]["flags"]["missing_pages"], [2])

    def test_metrics_count_comparable_pairs_and_tolerate_tied_ranks(self):
        batch = {"ranks": torch.tensor([[0, 0, 2], [1, 0, -1]]), "page_mask": self.batch["page_mask"]}
        predictions = [{"permutation": [1, 0, 2]}, {"permutation": [0, 1]}]
        result = metrics(predictions, batch)
        self.assertAlmostEqual(result["pairwise_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["kendall_tau"], 1 / math.sqrt(12))
        self.assertEqual(result["exact_sequence_match"], 0.5)

    def test_additional_metrics_and_document_length(self):
        result = metrics([{"permutation": [1, 2, 0]}, {"permutation": [0, 1]}], {
            "ranks": torch.tensor([[2, 0, 1], [1, 0, -1]]),
            "page_mask": self.batch["page_mask"],
        })
        self.assertAlmostEqual(result["spearman_rho"], 0)
        self.assertAlmostEqual(result["adjacency_accuracy"], 2 / 3)
        self.assertEqual(result["first_page_accuracy"], 0.5)
        self.assertEqual(result["last_page_accuracy"], 0.5)
        self.assertEqual(result["length_3_exact_sequence_match"], 1)
        self.assertEqual(result["length_2_exact_sequence_match"], 0)

    def test_adjacent_and_endpoint_heads_get_supervised_gradients(self):
        model = OrderModel("improved")
        weights = {"rank": 0, "pairwise": 0, "consistency": 0,
                   "adjacency": 1, "head": 1, "tail": 1}
        training_loss(model, self.batch, weights=weights).backward()
        for head in (model.adjacency_head, model.head_classifier, model.tail_classifier):
            self.assertGreater(head.weight.grad.abs().sum().item(), 0)

    def test_duplicate_images_and_noncontiguous_mask(self):
        self.batch["images"][1, 2] = self.batch["images"][1, 0]
        self.batch["page_mask"][1] = torch.tensor([True, False, True])
        self.batch["texts"][1][2] = "Trang 1/3\nĐề ngh�"
        prediction = predict(OrderModel("improved"), self.batch)[1]
        self.assertEqual(sorted(prediction["permutation"]), [0, 2])
        self.assertEqual(prediction["flags"]["duplicates"], [[0, 2]])
        self.assertEqual(prediction["flags"]["missing_pages"], [2, 3])
        self.assertEqual(prediction["flags"]["suspicious_text"], [2])

    def test_padded_modalities_do_not_affect_real_pages(self):
        model = OrderModel("improved").eval()
        expected = model(self.batch)
        self.batch["images"][1, 2] = 20
        self.batch["layout"][1, 2] = 50
        self.batch["texts"][1][2] = "Trang 24/30\nẢnh đệm"
        actual = model(self.batch)
        for key in ("rank_scores", "pair_logits"):
            torch.testing.assert_close(actual[key], expected[key])

    def test_decoder_recovers_known_order_from_strong_pair_scores(self):
        class FixedScores(torch.nn.Module):
            variant = "baseline"

            def forward(self, batch, options=None):
                scores = 8 * torch.tensor([[2.0, 0.0, 1.0], [0.0, 2.0, -1.0]])
                return {"rank_scores": scores, "pair_logits": scores[:, None, :] - scores[:, :, None],
                        "page_mask": batch["page_mask"]}

        for decoder in ("greedy", "beam"):
            predictions = predict(FixedScores(), self.batch, {"decoder": decoder})
            self.assertEqual([row["permutation"] for row in predictions], [[1, 2, 0], [0, 1]])
            scores = metrics(predictions, self.batch)
            self.assertEqual(scores["exact_sequence_match"], 1)
            self.assertEqual(scores["pairwise_accuracy"], 1)


if __name__ == "__main__":
    unittest.main()


def test_baseline_order_uses_text_and_exposes_evaluation_api():
    from models import model3_order as api

    model = api.OrderModel("baseline")
    batch = {"images": torch.zeros(1, 2, 3, 16, 16), "page_mask": torch.tensor([[True, True]]),
             "texts": [["Trang 1", "Trang 2"]], "layout": torch.zeros(1, 2, 8),
             "ranks": torch.tensor([[0, 1]])}
    output = model(batch)["pair_logits"]
    swapped = {**batch, "texts": [["Trang 2", "Trang 1"]]}
    assert not torch.allclose(output, model(swapped)["pair_logits"])
    assert api.metrics(api.predict(model, batch), batch)["document_count"] == 1
