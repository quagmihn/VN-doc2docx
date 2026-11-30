import unicodedata

import pytest


def test_ocr_metrics_normalize_vietnamese_and_split_by_script():
    from evaluation.ocr_metrics import metrics, diacritic_confusions

    references = ["Tiếng Việt 123", "má 45"]
    predictions = [
        {"text": unicodedata.normalize("NFD", references[0])},
        {"text": "ma 46"},
    ]
    batch = {"texts": references, "handwritten": [False, True]}
    values = metrics(predictions, batch)
    assert values["printed_cer"] == 0
    assert values["handwritten_cer"] == pytest.approx(2 / 5)
    assert values["handwritten_wer"] == 1
    assert values["handwritten_der"] == 1
    assert values["numeric_accuracy"] == 0.5
    assert diacritic_confusions(predictions, batch) == {"á→a": 1}


@pytest.mark.parametrize("variant", ["baseline", "improved"])
def test_ocr_models_train_and_decode(variant):
    import torch
    from models.model1_ocr import OCRModel, predict, training_loss

    model = OCRModel(variant, alphabet=" ậăb", hidden_size=16)
    batch = {
        "images": torch.rand(2, 3, 32, 32),
        "widths": torch.tensor([32, 20]),
        "texts": ["ba\u0323\u0302", "ă"],
    }
    loss = training_loss(model, batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert torch.count_nonzero(model.backbone[0].weight.grad) > 0
    result = predict(model, batch, {"max_length": 5, "beam_size": 2})
    assert len(result) == 2
    for item in result:
        assert item["text"] == unicodedata.normalize("NFC", item["text"])
        assert 0 <= item["confidence"] <= 1
        assert item["hypotheses"][0]["text"] == item["text"]


def test_improved_model_ignores_pixels_beyond_valid_width():
    import torch
    from models.model1_ocr import OCRModel

    model = OCRModel("improved", hidden_size=16).eval()
    images = torch.rand(1, 3, 32, 24)
    lengths = torch.tensor([15])
    inputs = torch.tensor([[1, 2]])
    modified = images.clone()
    modified[..., 15:] = 99
    with torch.no_grad():
        torch.testing.assert_close(model(images, lengths, inputs), model(modified, lengths, inputs))


def test_vietnamese_loss_masks_pad_and_penalizes_tone_errors():
    import torch
    from models.model1_ocr import OCRModel, vietnamese_diacritic_aware_loss

    model = OCRModel("improved", alphabet="aáâấb")
    glyph = model.char_to_id["ấ"]
    targets = torch.tensor([[glyph, model.PAD]])
    logits = torch.zeros(1, 2, model.vocab_size, requires_grad=True)
    tone_logits = torch.zeros(1, 2, model.factor_heads["tone"].out_features)
    tone_logits[0, 0, model.tone_targets[glyph]] = 4
    correct = tone_logits.requires_grad_()
    wrong = -correct.detach()
    loss = vietnamese_diacritic_aware_loss(logits, targets, model, factor_logits={"tone": correct})
    assert loss < vietnamese_diacritic_aware_loss(
        logits, targets, model, factor_logits={"tone": wrong}
    )
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, 0]) > 0
    assert torch.count_nonzero(logits.grad[0, 1]) == 0
    assert torch.count_nonzero(correct.grad[0, 0]) > 0
    assert torch.count_nonzero(correct.grad[0, 1]) == 0


def test_context_ranking_respects_protected_numbers_and_uncertainty():
    from models.model1_ocr import _rerank

    visual = [
        {"text": "hộp 123", "confidence": 0.55},
        {"text": "họp 456", "confidence": 0.54},
        {"text": "họp 123", "confidence": 0.53},
        {"text": "hợp 123", "confidence": 0.25},
    ]
    preferences = {"hộp 123": 0, "họp 456": 4, "họp 123": 1, "hợp 123": 3}
    assert _rerank(visual, {"context_scorer": preferences.__getitem__})[0] == visual[2]
    assert _rerank(visual, {"context_scorer": preferences.__getitem__, "context_confidence_threshold": 0.5}) == visual


def test_ctc_rejects_infeasible_repeats():
    import torch
    from models.model1_ocr import OCRModel, training_loss

    model = OCRModel("baseline", alphabet="ab", hidden_size=16)
    batch = {"images": torch.rand(1, 3, 32, 4), "widths": torch.tensor([4]), "texts": ["aa"]}
    with pytest.raises(ValueError, match="repeat separators"):
        training_loss(model, batch)


@pytest.mark.parametrize("variant", ["baseline", "improved"])
def test_ocr_predictions_independent_of_batch_padding_width(variant):
    import torch
    from torch.nn.functional import pad
    from models.model1_ocr import OCRModel

    model = OCRModel(variant, hidden_size=16).eval()
    images = torch.rand(1, 3, 32, 15)
    widths = torch.tensor([15])
    tokens = torch.tensor([[1, 2]]) if variant == "improved" else None
    with torch.no_grad():
        unpadded = model(images, widths, tokens)
        padded = model(pad(images, (0, 9)), widths, tokens)
    torch.testing.assert_close(unpadded, padded[:, :unpadded.shape[1]], atol=1e-6, rtol=1e-5)


def test_improved_ocr_trains_learned_factor_heads_and_ce_ablation():
    import torch
    from models.model1_ocr import OCRModel, training_loss

    model = OCRModel("improved", alphabet="aáâấb", hidden_size=16)
    batch = {"images": torch.rand(1, 3, 32, 16), "widths": torch.tensor([16]), "texts": ["ấ"]}
    loss = training_loss(model, batch)
    loss.backward()
    assert set(model.factor_heads) == {"base", "shape", "tone"}
    assert all(head.weight.grad.norm() > 0 for head in model.factor_heads.values())

    model.zero_grad(set_to_none=True)
    training_loss(model, batch, {"diacritic": 0.0}).backward()
    assert all(head.weight.grad is None for head in model.factor_heads.values())


def test_ctc_decoding_collapses_repetitions_and_respects_valid_steps():
    import torch
    from models.model1_ocr import OCRModel, _ctc_hypotheses

    model = OCRModel("baseline", alphabet="áb", hidden_size=16)
    accented = model.char_to_id["á"]
    plain = model.char_to_id["b"]
    steps = torch.tensor([accented, accented, model.PAD, accented, model.PAD, plain])
    logits = torch.nn.functional.one_hot(steps, model.vocab_size).float()[None]
    hypotheses = list(_ctc_hypotheses(model, logits, torch.tensor([5])))
    assert hypotheses[0][0]["text"] == "áá"


def test_transformer_cannot_see_future_tokens():
    import torch
    from models.model1_ocr import OCRModel

    model = OCRModel("improved", alphabet="aá", hidden_size=16).eval()
    images = torch.rand(1, 3, 32, 16)
    widths = torch.tensor([16])
    baseline = torch.tensor([[model.BOS, model.char_to_id["a"], model.char_to_id["á"]]])
    with torch.no_grad():
        full = model(images, widths, baseline)
        prefix = model(images, widths, baseline[:, :2])
    torch.testing.assert_close(full[:, :2], prefix, atol=1e-6, rtol=1e-5)


def test_gradient_checkpointing_preserves_ocr_backward():
    import torch
    from models.model1_ocr import OCRModel, training_loss

    model = OCRModel("improved", hidden_size=16, gradient_checkpointing=True)
    loss = training_loss(model, {"images": torch.rand(2, 3, 32, 24), "widths": torch.tensor([24, 20]),
                                 "texts": ["Đỏ", "Ủy"]})
    loss.backward()
    assert loss.isfinite()
    assert model.encoder.layers[0].linear1.weight.grad.abs().sum().item() > 0
