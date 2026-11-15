import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from ecg_classifier.m4.evaluation import evaluate_multitask, evaluate_multitask_by_dataset
from ecg_classifier.m4.loss import masked_multitask_loss
from ecg_classifier.m4.model import HEAD_OUTPUTS, SharedResNet1D


@unittest.skipIf(torch is None, "PyTorch optional training dependency is not installed")
class M4TorchTests(unittest.TestCase):
    def test_model_outputs_six_expected_head_shapes(self):
        model = SharedResNet1D(base_channels=16)
        model.eval()
        with torch.no_grad():
            outputs = model(torch.zeros(2, 12, 5000))
        self.assertEqual(set(outputs), set(HEAD_OUTPUTS))
        self.assertEqual({name: tuple(value.shape) for name, value in outputs.items()}, {
            "rhythm": (2, 7), "pvc": (2, 1), "pac": (2, 1),
            "bbb": (2, 3), "av_block": (2, 5), "st_elevation": (2, 1),
        })

    def test_masked_loss_ignores_unknown_and_handles_empty_head(self):
        logits = {
            "rhythm": torch.zeros(2, 7, requires_grad=True),
            "pvc": torch.zeros(2, 1, requires_grad=True),
            "pac": torch.zeros(2, 1, requires_grad=True),
            "bbb": torch.zeros(2, 3, requires_grad=True),
            "av_block": torch.zeros(2, 5, requires_grad=True),
            "st_elevation": torch.zeros(2, 1, requires_grad=True),
        }
        targets = {
            "rhythm": torch.tensor([0, -1]), "pvc": torch.tensor([1, -1]),
            "pac": torch.tensor([-1, -1]), "bbb": torch.tensor([-1, -1]),
            "av_block": torch.tensor([-1, -1]), "st_elevation": torch.tensor([0, -1]),
        }
        loss, details = masked_multitask_loss(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(details["valid_count"]["pac"], 0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits["pvc"].grad).all())

    def test_disabled_vfib_logit_receives_no_rhythm_loss_gradient(self):
        logits = {
            "rhythm": torch.zeros(1, 7, requires_grad=True),
            "pvc": torch.zeros(1, 1, requires_grad=True),
            "pac": torch.zeros(1, 1, requires_grad=True),
            "bbb": torch.zeros(1, 3, requires_grad=True),
            "av_block": torch.zeros(1, 5, requires_grad=True),
            "st_elevation": torch.zeros(1, 1, requires_grad=True),
        }
        targets = {
            "rhythm": torch.tensor([0]), "pvc": torch.tensor([-1]),
            "pac": torch.tensor([-1]), "bbb": torch.tensor([-1]),
            "av_block": torch.tensor([-1]), "st_elevation": torch.tensor([-1]),
        }
        loss, _ = masked_multitask_loss(logits, targets, disabled_classes={"rhythm": [5]})
        loss.backward()
        self.assertEqual(float(logits["rhythm"].grad[0, 5]), 0.0)

    def test_class_weighted_ce_is_finite_when_batch_has_only_unseen_class(self):
        logits = {
            "rhythm": torch.zeros(1, 7, requires_grad=True), "pvc": torch.zeros(1, 1, requires_grad=True),
            "pac": torch.zeros(1, 1, requires_grad=True), "bbb": torch.zeros(1, 3, requires_grad=True),
            "av_block": torch.zeros(1, 5, requires_grad=True), "st_elevation": torch.zeros(1, 1, requires_grad=True),
        }
        targets = {
            "rhythm": torch.tensor([-1]), "pvc": torch.tensor([-1]), "pac": torch.tensor([-1]),
            "bbb": torch.tensor([-1]), "av_block": torch.tensor([3]), "st_elevation": torch.tensor([-1]),
        }
        weights = {head: [1.0] * (2 if HEAD_OUTPUTS[head] == 1 else HEAD_OUTPUTS[head]) for head in HEAD_OUTPUTS}
        weights["av_block"] = [1.0, 1.0, 1.0, 0.0, 1.0]
        loss, _ = masked_multitask_loss(logits, targets, class_weights=weights)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss.detach()), 0.0)


class M4EvaluationTests(unittest.TestCase):
    def test_unknown_labels_are_excluded_and_confusion_is_reported(self):
        logits = {
            "rhythm": np.zeros((2, 7)), "pvc": np.asarray([[1.0], [-1.0]]),
            "pac": np.zeros((2, 1)), "bbb": np.zeros((2, 3)),
            "av_block": np.zeros((2, 5)), "st_elevation": np.zeros((2, 1)),
        }
        targets = {
            "rhythm": np.asarray([0, -1]), "pvc": np.asarray([1, -1]),
            "pac": np.asarray([-1, -1]), "bbb": np.asarray([-1, -1]),
            "av_block": np.asarray([-1, -1]), "st_elevation": np.asarray([-1, -1]),
        }
        result = evaluate_multitask(logits, targets)
        self.assertEqual(result["rhythm"]["known_support"], 1)
        self.assertEqual(result["rhythm"]["unknown_excluded"], 1)
        self.assertEqual(result["pvc"]["confusion_matrix"], [[0, 0], [0, 1]])
        self.assertEqual(result["pac"]["known_support"], 0)

    def test_metrics_can_be_reported_per_dataset(self):
        logits = {
            "rhythm": np.zeros((2, 7)), "pvc": np.zeros((2, 1)),
            "pac": np.zeros((2, 1)), "bbb": np.zeros((2, 3)),
            "av_block": np.zeros((2, 5)), "st_elevation": np.zeros((2, 1)),
        }
        targets = {
            "rhythm": np.asarray([0, 6]), "pvc": np.asarray([-1, -1]),
            "pac": np.asarray([-1, -1]), "bbb": np.asarray([-1, -1]),
            "av_block": np.asarray([-1, -1]), "st_elevation": np.asarray([-1, -1]),
        }
        result = evaluate_multitask_by_dataset(logits, targets, np.asarray(["SHAOXING", "PTB_XL"]))
        self.assertEqual(set(result), {"SHAOXING", "PTB_XL"})
        self.assertEqual(result["PTB_XL"]["rhythm"]["known_support"], 1)

    def test_binary_auc_metrics_use_scores_and_known_targets(self):
        logits = {
            "rhythm": np.zeros((2, 7)), "pvc": np.asarray([[-2.0], [2.0]]),
            "pac": np.zeros((2, 1)), "bbb": np.zeros((2, 3)),
            "av_block": np.zeros((2, 5)), "st_elevation": np.zeros((2, 1)),
        }
        targets = {
            "rhythm": np.asarray([-1, -1]), "pvc": np.asarray([0, 1]),
            "pac": np.asarray([-1, -1]), "bbb": np.asarray([-1, -1]),
            "av_block": np.asarray([-1, -1]), "st_elevation": np.asarray([-1, -1]),
        }
        result = evaluate_multitask(logits, targets)["pvc"]
        self.assertAlmostEqual(result["macro_auroc_ovr"], 1.0)
        self.assertAlmostEqual(result["macro_auprc_ovr"], 1.0)

    def test_disabled_vfib_is_not_selected_by_rhythm_predictions(self):
        logits = {
            "rhythm": np.asarray([[0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 1.0]]),
            "pvc": np.zeros((1, 1)), "pac": np.zeros((1, 1)),
            "bbb": np.zeros((1, 3)), "av_block": np.zeros((1, 5)),
            "st_elevation": np.zeros((1, 1)),
        }
        targets = {
            "rhythm": np.asarray([6]), "pvc": np.asarray([-1]), "pac": np.asarray([-1]),
            "bbb": np.asarray([-1]), "av_block": np.asarray([-1]), "st_elevation": np.asarray([-1]),
        }
        result = evaluate_multitask(logits, targets, disabled_classes={"rhythm": [5]})
        self.assertEqual(result["rhythm"]["confusion_matrix"][6][6], 1)
        self.assertTrue(all(row[5] == 0 for row in result["rhythm"]["confusion_matrix"]))


if __name__ == "__main__":
    unittest.main()
