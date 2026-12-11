import unittest
import json

from fastapi.testclient import TestClient

from backend import main as api


CSV_HEADER = (
    "value,time,amount_log,amount_deviation,sender_transaction_count,"
    "receiver_transaction_count,sender_total_amount,receiver_total_amount\n"
)
VALID_CSV_ROWS = "10,120,2.4,-1,1,2,10,20\n20,121,3.0,0.5,2,3,20,30\n"


class DashboardApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(api.app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)

    def test_health_and_individual_prediction(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        health_payload = health.json()
        self.assertTrue(health_payload["model_loaded"])
        self.assertTrue(health_payload["scaler_loaded"])

        with api.CONFIG_PATH.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
        self.assertEqual(config["feature_columns"], list(api.FEATURE_COLUMNS))
        self.assertEqual(api.scaler.n_features_in_, len(api.FEATURE_COLUMNS))
        self.assertEqual(health_payload["threshold"], config["threshold"])

        response = self.client.post("/predict", json={
            "value": 10,
            "time": 120,
            "amount_log": 2.4,
            "amount_deviation": -1,
            "sender_transaction_count": 1,
            "receiver_transaction_count": 2,
            "sender_total_amount": 10,
            "receiver_total_amount": 20,
        })
        self.assertEqual(response.status_code, 200)
        self.assertIn("fraud_probability", response.json())
        self.assertIn(response.json()["classification"], {"FRAUD", "LEGITIMATE"})
        prediction = response.json()
        self.assertEqual(
            prediction["prediction"],
            int(prediction["fraud_probability"] >= prediction["threshold"]),
        )

        invalid = self.client.post("/predict", json={
            "value": -1,
            "time": 120,
            "amount_log": 2.4,
            "amount_deviation": -1,
            "sender_transaction_count": 1,
            "receiver_transaction_count": 2,
            "sender_total_amount": 10,
            "receiver_total_amount": 20,
        })
        self.assertEqual(invalid.status_code, 422)

    def test_csv_prediction_and_missing_column_validation(self):
        response = self.client.post(
            "/predict-csv",
            files={
                "file": (
                    "transactions.csv",
                    CSV_HEADER + VALID_CSV_ROWS,
                    "text/csv",
                )
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["total_transactions"], 2)
        self.assertEqual(len(payload["results"]), 2)
        self.assertEqual(
            payload["suspicious_transactions"]
            + payload["lower_risk_transactions"],
            2,
        )
        self.assertEqual(
            payload["suspicious_transactions"],
            sum(row["prediction"] for row in payload["results"]),
        )
        self.assertTrue(
            all(
                row["prediction"] == int(
                    row["fraud_probability"] >= payload["threshold"]
                )
                for row in payload["results"]
            )
        )

        invalid = self.client.post(
            "/predict-csv",
            files={"file": ("invalid.csv", "value,time\n10,120\n", "text/csv")},
        )
        self.assertEqual(invalid.status_code, 400)
        self.assertIn("Missing required columns", invalid.json()["detail"])

        extra_value = self.client.post(
            "/predict-csv",
            files={
                "file": (
                    "extra.csv",
                    CSV_HEADER + "10,120,2.4,-1,1,2,10,20,unexpected\n",
                    "text/csv",
                )
            },
        )
        self.assertEqual(extra_value.status_code, 400)

    def test_csv_rejects_empty_invalid_numeric_and_wrong_file_type(self):
        cases = [
            ("empty.csv", "", "The uploaded CSV is empty."),
            (
                "invalid.csv",
                CSV_HEADER + "not-a-number,120,2.4,-1,1,2,10,20\n",
                "Invalid or missing feature value in CSV row 2.",
            ),
        ]
        for filename, contents, expected_detail in cases:
            with self.subTest(filename=filename):
                response = self.client.post(
                    "/predict-csv",
                    files={"file": (filename, contents, "text/csv")},
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["detail"], expected_detail)

        wrong_type = self.client.post(
            "/predict-csv",
            files={"file": ("transactions.txt", CSV_HEADER + VALID_CSV_ROWS)},
        )
        self.assertEqual(wrong_type.status_code, 400)
        self.assertEqual(wrong_type.json()["detail"], "Please upload a CSV file.")

    def test_csv_enforces_upload_and_row_limits(self):
        oversized = self.client.post(
            "/predict-csv",
            files={
                "file": (
                    "oversized.csv",
                    b"x" * (api.MAX_UPLOAD_BYTES + 1),
                    "text/csv",
                )
            },
        )
        self.assertEqual(oversized.status_code, 413)

        too_many_rows = CSV_HEADER + (
            "10,120,2.4,-1,1,2,10,20\n" * (api.MAX_CSV_ROWS + 1)
        )
        row_limit = self.client.post(
            "/predict-csv",
            files={"file": ("too-many.csv", too_many_rows, "text/csv")},
        )
        self.assertEqual(row_limit.status_code, 400)
        self.assertIn("Maximum", row_limit.json()["detail"])

    def test_dashboard_endpoints_return_saved_data_contracts(self):
        summary = self.client.get("/dashboard/summary")
        self.assertEqual(summary.status_code, 200)
        payload = summary.json()
        self.assertGreater(payload["dataset"]["total_transactions"], 0)
        self.assertEqual(len(payload["models"]), 3)
        self.assertEqual(
            payload["privacy"]["differential_privacy"]["status"],
            "not_validated",
        )
        self.assertIsNone(payload["privacy"]["differential_privacy"]["metrics"])
        self.assertIn(
            "hard-coded placeholder",
            payload["privacy"]["differential_privacy"]["notice"],
        )
        federated = next(
            model for model in payload["models"]
            if model["name"] == "Federated GraphSAGE"
        )
        self.assertEqual(federated["status"], "saved_evaluation")
        self.assertTrue(
            payload["privacy"]["membership_inference"]["metrics"]["attack_auc"]
            > 0
        )
        self.assertEqual(
            payload["privacy"]["membership_inference"]["status"],
            "diagnostic_only",
        )

        network = self.client.get("/dashboard/network?limit=8")
        self.assertEqual(network.status_code, 200)
        self.assertLessEqual(network.json()["sampled_transactions"], 8)
        self.assertTrue(network.json()["nodes"])
        self.assertTrue(network.json()["edges"])


if __name__ == "__main__":
    unittest.main()
