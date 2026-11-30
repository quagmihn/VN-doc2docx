import unittest

import torch

from models.model2_layout import (
    LAYOUT_CLASSES,
    LayoutModel,
    metrics,
    predict,
    structure_consistency_loss,
    training_loss,
)


class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def setUp(self):
        self.target = {
            "boxes": torch.tensor([[0.1, 0.1, 0.9, 0.9], [0.2, 0.2, 0.4, 0.4]]),
            "labels": torch.tensor(
                [LAYOUT_CLASSES.index("table"), LAYOUT_CLASSES.index("table_cell")]
            ),
            "styles": torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 1.0]]),
            "font_sizes": torch.tensor([-1.0, 12.0]),
            "order": torch.tensor([0, 1]),
            "parents": torch.tensor([-1, 0]),
        }
        self.batch = {"images": torch.rand(1, 3, 32, 48), "targets": [self.target]}

    def test_variants_train_and_decode_boxes(self):
        for variant in ("baseline", "improved"):
            with self.subTest(variant=variant):
                model = LayoutModel(variant=variant, num_queries=8)
                loss = training_loss(model, self.batch)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertGreater(next(model.backbone.parameters()).grad.abs().sum(), 0)
                if variant == "improved":
                    self.assertGreater(model.parent_query.weight.grad.abs().sum(), 0)
                model.eval()
                decoded = predict(model, self.batch, {"score_threshold": 0})[0]
                self.assertEqual(len(decoded), 8)
                for item in decoded:
                    x1, y1, x2, y2 = item["box"]
                    self.assertTrue(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1)
                    self.assertEqual(len(item["styles"]), 3)
                self.assertEqual(sorted(item["order"] for item in decoded), list(range(8)))

    def test_empty_page_and_missing_auxiliary_annotations(self):
        model = LayoutModel(num_queries=4)
        batch = {
            "images": self.batch["images"],
            "targets": [{"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}],
        }
        loss = training_loss(model, batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        decoded = predict(model.eval(), batch, {"score_threshold": 1})[0]
        self.assertEqual(decoded, [])

    def test_structure_penalty_orders_and_contains_children(self):
        valid_boxes = self.target["boxes"].clone().requires_grad_()
        bad_boxes = torch.tensor([[0.1, 0.1, 0.9, 0.9], [0.0, 0.2, 0.4, 0.4]], requires_grad=True)
        good = structure_consistency_loss(valid_boxes, torch.tensor([0.0, 1.0]), self.target)
        bad = structure_consistency_loss(bad_boxes, torch.tensor([1.0, 0.0]), self.target)
        self.assertGreater(bad, good)
        bad.backward()
        self.assertGreater(bad_boxes.grad.abs().sum(), 0)
        missing = {**self.target, "parents": torch.tensor([-2, -2]), "order": torch.tensor([-1, -1])}
        self.assertEqual(structure_consistency_loss(bad_boxes, torch.zeros(2), missing).item(), 0)

    def test_partial_annotations_mask_auxiliary_heads(self):
        model = LayoutModel(num_queries=4, variant="improved")
        self.target.update(
            styles=torch.full((2, 3), -1.0),
            font_sizes=torch.full((2,), -1.0),
            order=torch.full((2,), -1),
            parents=torch.full((2,), -2),
        )
        weights = {name: 0.0 for name in ("class", "bbox", "giou")}
        loss = training_loss(model, self.batch, weights)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertTrue(torch.isfinite(next(model.parameters()).grad).all())

    def test_perfect_detection_and_partial_style_metrics(self):
        predictions = [[
            {"label": "table", "box": self.target["boxes"][0].tolist(), "confidence": 0.99,
             "styles": [0.1, 0.9, 0.1], "font_size": 250.0, "order": 0, "parent": None},
            {"label": "table_cell", "box": self.target["boxes"][1].tolist(), "confidence": 0.98,
             "styles": [0.9, 0.1, 0.9], "font_size": 12.0, "order": 1, "parent": 0},
        ]]
        result = metrics(predictions, self.batch)
        for name in ("map50", "map50_95", "style_accuracy", "reading_order_accuracy", "parent_accuracy"):
            self.assertAlmostEqual(result[name], 1)
        self.assertEqual(result["font_size_mae"], 0)
        predictions[0].reverse()
        self.assertEqual(metrics(predictions, self.batch)["reading_order_accuracy"], 1)
        predictions[0][0]["order"] = -1
        self.assertEqual(metrics(predictions, self.batch)["reading_order_accuracy"], 0)
