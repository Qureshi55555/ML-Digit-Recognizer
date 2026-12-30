import unittest
from fastapi.testclient import TestClient
from app import app
from ml.train import split

api = TestClient(app)

class Tests(unittest.TestCase):
    def test_accuracy(self):
        best = api.get("/api/metrics").json()
        row = next(r for r in best["results"] if r["model"] == best["best"])
        self.assertGreater(row["accuracy"], 95)

    def test_predict_known_image(self):
        _, X, _, y = split()
        r = api.post("/api/predict", json={"pixels": list(X[0] * 16)}).json()
        self.assertEqual(r["digit"], int(y[0]))

    def test_invalid_input(self):
        self.assertEqual(api.post("/api/predict", json={"pixels": [0] * 64}).status_code, 400)
        self.assertEqual(api.post("/api/predict", json={"pixels": [1]}).status_code, 422)

if __name__ == "__main__":
    unittest.main()
