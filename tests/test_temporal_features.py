import unittest

import pandas as pd

from data_processing.temporal_feature_engineering import create_temporal_features


class TemporalFeatureTests(unittest.TestCase):
    def test_activity_features_exclude_same_period_and_future_transactions(self):
        transactions = pd.DataFrame([
            {"sourceNodeId": "A", "targetNodeId": "B", "value": 10, "time": 1},
            {"sourceNodeId": "A", "targetNodeId": "C", "value": 20, "time": 1},
            {"sourceNodeId": "A", "targetNodeId": "B", "value": 30, "time": 2},
            {"sourceNodeId": "A", "targetNodeId": "D", "value": 40, "time": 105},
        ])

        result = create_temporal_features(transactions)
        first_period = result[result["time"] == 1]
        second_period = result[result["time"] == 2].iloc[0]
        future_period = result[result["time"] == 105].iloc[0]

        self.assertTrue((first_period["sender_transaction_count"] == 0).all())
        self.assertEqual(second_period["sender_transaction_count"], 2)
        self.assertEqual(future_period["sender_transaction_count"], 3)

    def test_rejects_negative_transaction_amounts(self):
        transactions = pd.DataFrame([
            {"sourceNodeId": "A", "targetNodeId": "B", "value": -1, "time": 1},
        ])

        with self.assertRaisesRegex(ValueError, "non-negative"):
            create_temporal_features(transactions)

    def test_future_test_transactions_do_not_change_earlier_features(self):
        transactions = pd.DataFrame([
            {"sourceNodeId": "A", "targetNodeId": "B", "value": 10, "time": 1},
            {"sourceNodeId": "A", "targetNodeId": "C", "value": 20, "time": 2},
        ])
        with_future_test_row = pd.concat([
            transactions,
            pd.DataFrame([
                {"sourceNodeId": "Z", "targetNodeId": "A", "value": 100000, "time": 120},
            ]),
        ], ignore_index=True)

        original = create_temporal_features(transactions).set_index(
            ["sourceNodeId", "targetNodeId", "time"]
        )
        extended = create_temporal_features(with_future_test_row).set_index(
            ["sourceNodeId", "targetNodeId", "time"]
        ).loc[original.index]
        feature_columns = [
            "amount_deviation",
            "sender_transaction_count",
            "receiver_transaction_count",
            "sender_total_amount",
            "receiver_total_amount",
        ]

        pd.testing.assert_frame_equal(
            original[feature_columns],
            extended[feature_columns],
        )


if __name__ == "__main__":
    unittest.main()
