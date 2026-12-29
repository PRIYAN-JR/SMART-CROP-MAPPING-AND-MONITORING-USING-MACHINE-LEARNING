from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from agri_ml.data import CropSequenceDataset, collate_sequences, discover_images, read_manifest
from agri_ml.predict import load_model, predict_images, predict_manifest
from agri_ml.sensors import load_sensor_data, match_sensor_readings
from agri_ml.train import main as train_main


class ProjectPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "data" / "images").mkdir(parents=True)
        (self.root / "models").mkdir()
        (self.root / "outputs").mkdir()
        self.rows = []
        fixtures = [
            ("train_a", "2026-06-01", "corn", "healthy", "train"),
            ("train_a", "2026-06-15", "corn", "healthy", "train"),
            ("train_b", "2026-06-01", "wheat", "stressed", "train"),
            ("val_a", "2026-06-01", "corn", "healthy", "val"),
            ("val_b", "2026-06-01", "wheat", "stressed", "val"),
            ("test_a", "2026-06-01", "corn", "healthy", "test"),
        ]
        for index, (sequence_id, observation_date, crop_label, health_label, split) in enumerate(fixtures):
            filename = f"{sequence_id}_{observation_date}.png"
            Image.new("RGB", (48, 48), (25 + index * 20, 120, 35)).save(self.root / "data" / "images" / filename)
            self.rows.append({
                "image_path": f"data/images/{filename}",
                "sequence_id": sequence_id,
                "observation_date": observation_date,
                "crop_label": crop_label,
                "health_label": health_label,
                "latitude": 11.0 + index / 10000,
                "longitude": 76.9,
                "split": split,
            })
        self.manifest = self.root / "data" / "manifest.csv"
        pd.DataFrame(self.rows).to_csv(self.manifest, index=False)

    def tearDown(self):
        self.temp.cleanup()

    def test_image_discovery_and_date_ordered_variable_sequences(self):
        frame = read_manifest(self.manifest)
        new = discover_images(self.root / "data" / "images", frame, self.root)
        self.assertTrue(new.empty)
        dataset = CropSequenceDataset(frame, self.root, "train", ["corn", "wheat"], ["healthy", "stressed"])
        self.assertEqual(len(dataset), 2)
        self.assertEqual(len(dataset[0]["images"]), 2)
        batch = collate_sequences([dataset[0], dataset[1]])
        self.assertEqual(sorted(batch["lengths"].tolist()), [1, 2])

    def test_single_and_multiple_image_inference_after_training(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with patch.object(sys, "argv", ["agri_ml.train", "--manifest", str(self.manifest), "--epochs", "1", "--batch-size", "2"]):
                train_main()
        finally:
            os.chdir(previous)
        model_files = list((self.root / "models").glob("*.pt"))
        self.assertEqual(len(model_files), 1)
        model, checkpoint, device = load_model(model_files[0])
        one = Image.open(self.root / "data" / "images" / "train_b_2026-06-01.png").convert("RGB")
        two = Image.open(self.root / "data" / "images" / "train_a_2026-06-01.png").convert("RGB")
        self.assertIn("crop_label", predict_images(model, checkpoint, [one], device))
        self.assertIn("health_confidence", predict_images(model, checkpoint, [one, two], device))
        frame = read_manifest(self.manifest)
        history = predict_manifest(frame, model, checkpoint, self.root, "test", device)
        self.assertEqual(len(history), 1)
        self.assertTrue(pd.notna(history.iloc[0]["crop_prediction"]))

    def test_sensor_missing_and_time_location_match(self):
        sensor_path = self.root / "data" / "sensor_data.csv"
        frame, message = load_sensor_data(sensor_path)
        self.assertTrue(frame.empty)
        self.assertIn("not present", message)
        sensor = pd.DataFrame([{
            "timestamp": "2026-06-01T01:00:00Z", "soil_moisture": 42,
            "temperature": 24, "humidity": 60, "light_intensity": 500,
            "latitude": 11.0, "longitude": 76.9,
        }])
        drone = pd.DataFrame([{
            "sequence_id": "field_a", "observation_date": pd.Timestamp("2026-06-01T01:10:00Z"),
            "latitude": 11.0001, "longitude": 76.9001,
        }])
        matches = match_sensor_readings(drone, sensor, max_hours=2, max_distance_m=500)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches.iloc[0]["match_method"], "time and location")

    def test_unreadable_image_is_skipped_with_a_message(self):
        bad_path = self.root / "data" / "images" / "broken.png"
        bad_path.write_text("not an image", encoding="utf-8")
        broken_row = dict(self.rows[0])
        broken_row.update({"image_path": "data/images/broken.png", "sequence_id": "broken", "observation_date": "2026-06-20"})
        frame = pd.concat([read_manifest(self.manifest), pd.DataFrame([broken_row])], ignore_index=True)
        dataset = CropSequenceDataset(frame, self.root, "train", ["corn", "wheat"], ["healthy", "stressed"])
        self.assertEqual(len(dataset), 2)
        self.assertEqual(len(dataset.skipped), 1)
        self.assertIn("Cannot read image", dataset.skipped[0])


if __name__ == "__main__":
    unittest.main()
