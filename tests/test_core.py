import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avid.losses.consensus import consensus_loss
from avid.losses.neighbor import neighbor_kl, update_cosine_gate
from avid.adaptation.gates import reduce_loss, select_gate
from avid.data.loader import ImageListWithIndex


class CoreTests(unittest.TestCase):
    def test_consensus_and_neighbor_gradients(self):
        student = torch.randn(8, 4, requires_grad=True)
        teacher = torch.randn(8, 4)
        total, details = consensus_loss(student, teacher, 1.0, 0.1, 1.0)
        distribution = torch.softmax(torch.randn(8, 4), dim=1)
        vector = neighbor_kl(student, distribution)
        main_grad = torch.autograd.grad(total, student, retain_graph=True)[0]
        neighbor_grad = student.softmax(1) - distribution
        cosine, agreement = update_cosine_gate(main_grad, neighbor_grad)
        loss, denominator = reduce_loss(vector, agreement)
        self.assertEqual(total.ndim, 0)
        self.assertEqual(loss.ndim, 0)
        self.assertEqual(denominator.item(), 8)
        self.assertEqual(cosine.shape, agreement.shape)
        self.assertEqual(cosine.shape, (8,))
        self.assertEqual(details["fused_logits"].shape, (8, 4))

    def test_no_gate_admits_every_sample(self):
        cosine = torch.tensor([-0.2, 0.1, 0.3, -0.5])
        agreement = (cosine > 0).float()
        gate = select_gate("no_gate", agreement)
        self.assertTrue(torch.equal(gate, torch.ones_like(agreement)))

    def test_relative_image_lists_use_dataset_root(self):
        dataset = ImageListWithIndex(
            ["office-home/Art/example.jpg 3"],
            image_root="dataset-root",
        )
        path, label = dataset.records[0]
        self.assertEqual(
            path,
            Path("dataset-root") / "office-home" / "Art" / "example.jpg",
        )
        self.assertEqual(label, 3)


if __name__ == "__main__":
    unittest.main()
