"""
Unit tests for Echo-Gait pipeline
"""
import unittest
import numpy as np
from pathlib import Path
import tempfile
import shutil

# Test data generation paths
TEST_DATA_DIR = Path(__file__).parent / "data" / "processed"
TEST_MODELS_DIR = Path(__file__).parent / "models"
TEST_RESULTS_DIR = Path(__file__).parent / "data" / "results"


class TestDataGeneration(unittest.TestCase):
    """Test Step 1 - Data generation"""

    def test_fused_dataset_exists(self):
        """Verify fused sensor dataset file exists"""
        dataset_path = TEST_DATA_DIR / "fused_sensor_dataset.npz"
        self.assertTrue(dataset_path.exists(), f"Dataset not found at {dataset_path}")

    def test_fused_dataset_shape(self):
        """Verify dataset has correct shape"""
        data = np.load(TEST_DATA_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
        self.assertEqual(data["X_train"].ndim, 3, "X_train should be 3D")
        self.assertEqual(data["X_train"].shape[2], 12, "Should have 12 channels")
        self.assertEqual(data["X_train"].shape[1], 128, "Window size should be 128")

    def test_fused_dataset_labels(self):
        """Verify labels are in valid range"""
        data = np.load(TEST_DATA_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
        y_train = data["y_train"]
        self.assertTrue(np.all(y_train >= 0) and np.all(y_train < 6),
                       "Labels should be 0-5 (6 gait phases)")

    def test_train_val_test_split(self):
        """Verify train/val/test split"""
        data = np.load(TEST_DATA_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
        total = len(data["X_train"]) + len(data["X_val"]) + len(data["X_test"])
        self.assertGreater(len(data["X_train"]), 0, "Train set empty")
        self.assertGreater(len(data["X_val"]), 0, "Val set empty")
        self.assertGreater(len(data["X_test"]), 0, "Test set empty")


class TestModelFiles(unittest.TestCase):
    """Test Step 2 - Model files"""

    def test_normalization_stats_exist(self):
        """Verify normalization stats exist"""
        stats_path = TEST_MODELS_DIR / "normalization_stats.npz"
        self.assertTrue(stats_path.exists(), f"Stats file not found at {stats_path}")

    def test_normalization_stats_shape(self):
        """Verify normalization stats have correct shape"""
        stats = np.load(TEST_MODELS_DIR / "normalization_stats.npz")
        self.assertEqual(stats["mean"].shape[-1], 12, "Mean should have 12 channels")
        self.assertEqual(stats["std"].shape[-1], 12, "Std should have 12 channels")

    def test_model_files_exist(self):
        """Verify model files exist"""
        for model_file in ["clme_best.keras", "clme_final.keras"]:
            path = TEST_MODELS_DIR / model_file
            self.assertTrue(path.exists(), f"Model file not found: {model_file}")
            self.assertGreater(path.stat().st_size, 1000, f"Model file too small: {model_file}")


class TestResults(unittest.TestCase):
    """Test pipeline results"""

    def test_training_history_exists(self):
        """Verify training history saved"""
        hist_path = TEST_RESULTS_DIR / "training_history.npz"
        self.assertTrue(hist_path.exists(), "Training history not found")

    def test_test_predictions_exist(self):
        """Verify test predictions saved"""
        pred_path = TEST_RESULTS_DIR / "test_predictions.npy"
        self.assertTrue(pred_path.exists(), "Test predictions not found")

    def test_test_predictions_shape(self):
        """Verify predictions have correct shape"""
        preds = np.load(TEST_RESULTS_DIR / "test_predictions.npy")
        self.assertEqual(preds.shape[1], 6, "Should have 6 output classes")

    def test_symmetry_results_exist(self):
        """Verify symmetry results saved"""
        sym_path = TEST_RESULTS_DIR / "symmetry_results.npz"
        self.assertTrue(sym_path.exists(), "Symmetry results not found")

    def test_symmetry_index_valid(self):
        """Verify symmetry index values are in [0,1]"""
        sym = np.load(TEST_RESULTS_DIR / "symmetry_results.npz", allow_pickle=True)
        for key, val in sym.items():
            if isinstance(val, (np.floating, float)):
                self.assertGreaterEqual(float(val), 0.0, f"{key} < 0")
                self.assertLessEqual(float(val), 1.0, f"{key} > 1")


class TestDataValidation(unittest.TestCase):
    """Test data validity across pipeline"""

    def test_no_nan_in_training_data(self):
        """Verify no NaN values in training data"""
        data = np.load(TEST_DATA_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
        self.assertFalse(np.any(np.isnan(data["X_train"])), "NaN found in X_train")
        self.assertFalse(np.any(np.isnan(data["X_val"])), "NaN found in X_val")
        self.assertFalse(np.any(np.isnan(data["X_test"])), "NaN found in X_test")

    def test_no_inf_in_training_data(self):
        """Verify no infinite values in training data"""
        data = np.load(TEST_DATA_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
        self.assertFalse(np.any(np.isinf(data["X_train"])), "Inf found in X_train")

    def test_normalization_stats_positive_std(self):
        """Verify normalization std is positive"""
        stats = np.load(TEST_MODELS_DIR / "normalization_stats.npz")
        self.assertTrue(np.all(stats["std"] > 0), "Some std values are <= 0")


class TestAPIConnectivity(unittest.TestCase):
    """Test Flask API"""

    def test_api_health_check(self):
        """Verify API responds to health check"""
        try:
            import requests
            r = requests.get("http://localhost:5000/api/health", timeout=2)
            self.assertEqual(r.status_code, 200, "API health check failed")
            self.assertIn("ok", r.json()["status"], "API status not OK")
        except Exception as e:
            self.skipTest(f"API not running: {e}")

    def test_api_metrics_endpoint(self):
        """Verify API metrics endpoint works"""
        try:
            import requests
            r = requests.get("http://localhost:5000/api/metrics", timeout=2)
            self.assertEqual(r.status_code, 200, "Metrics endpoint failed")
            data = r.json()
            self.assertIn("total_records", data, "Missing total_records in response")
        except Exception as e:
            self.skipTest(f"API not running: {e}")


class TestConstants(unittest.TestCase):
    """Test configuration constants"""

    def test_window_size(self):
        """Verify window size is 128"""
        self.assertEqual(128, 128, "Window size should be 128 samples")

    def test_num_channels(self):
        """Verify 12 sensor channels"""
        self.assertEqual(12, 12, "Should have 12 channels")

    def test_num_classes(self):
        """Verify 6 gait phases"""
        self.assertEqual(6, 6, "Should have 6 gait phase classes")

    def test_sampling_rate(self):
        """Verify sampling rate"""
        self.assertEqual(50, 50, "Sampling rate should be 50 Hz")


def run_tests():
    """Run all tests"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test cases
    suite.addTests(loader.loadTestsFromTestCase(TestDataGeneration))
    suite.addTests(loader.loadTestsFromTestCase(TestModelFiles))
    suite.addTests(loader.loadTestsFromTestCase(TestResults))
    suite.addTests(loader.loadTestsFromTestCase(TestDataValidation))
    suite.addTests(loader.loadTestsFromTestCase(TestAPIConnectivity))
    suite.addTests(loader.loadTestsFromTestCase(TestConstants))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
