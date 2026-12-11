import unittest

import torch

from federated_graph_data import make_local_graph


class LocalGraphTests(unittest.TestCase):
    def test_induced_subgraph_excludes_cross_partition_edges(self):
        graph_data = {
            "x": torch.tensor([[1.0], [2.0], [3.0]]),
            "y": torch.tensor([0.0, 1.0, 0.0]),
            "edge_index": torch.tensor([[0, 1, 2], [1, 2, 0]]),
            "train_mask": torch.tensor([True, True, False]),
            "val_mask": torch.tensor([False, False, True]),
            "test_mask": torch.tensor([False, False, False]),
            "account_ids": ["a", "b", "c"],
        }

        local = make_local_graph(graph_data, torch.tensor([0, 1]))

        self.assertEqual(local["x"].flatten().tolist(), [1.0, 2.0])
        self.assertEqual(local["edge_index"].tolist(), [[0], [1]])
        self.assertEqual(local["account_ids"], ["a", "b"])
        self.assertTrue(local["train_mask"].all())


if __name__ == "__main__":
    unittest.main()
