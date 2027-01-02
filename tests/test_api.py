import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health(self):
        body = self.client.get("/health").json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["demo"], "historical")

    def test_forecast_shape_and_band_order(self):
        response = self.client.get("/forecast", params={"date": "2020-04-15"})
        self.assertEqual(response.status_code, 200)
        hours = response.json()["hours"]
        self.assertEqual(len(hours), 24)
        for hour in hours:
            self.assertLessEqual(hour["p10_mw"], hour["p90_mw"])

    def test_invalid_date(self):
        self.assertEqual(
            self.client.get("/forecast", params={"date": "2030-01-01"}).status_code, 404)


if __name__ == "__main__":
    unittest.main()
