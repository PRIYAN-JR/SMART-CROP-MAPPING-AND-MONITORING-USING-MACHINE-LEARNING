# Crop image CNN-LSTM semester demonstration

- Dataset: [Agriculture crop images on Kaggle](https://www.kaggle.com/datasets/aman2000jaiswal/agriculture-crop-images)
- Kaggle folders used: original `crop_images` Rice, Wheat, Maize, Jute, and Sugarcane, 40–41 images each. Augmented `kag2` items are not used.
- Pulses is represented by one Common Bean RGB UAV image per real plot (CC BY 4.0). Soybean is represented by one genuine HTP-Soy UAV RGB image per plot (CC0 1.0).
- The result is a seven-class single-image review demo. Kaggle image viewpoints are mixed and their UAV origin is unverified. Only Pulses and Soybean are from verified UAV sources, so the demo is not UAV-only.
- Known plot groups for Common Bean and HTP-Soy stay disjoint across train/validation/test. Kaggle has no published plot identifiers and uses random image splitting.
- The LSTM receives one image per example in this demo. It does not learn temporal change.
- Kaggle's license is listed as `Other (specified in description)`. Review Kaggle terms before redistribution.
- The separate verified-UAV model uses real sequences for Common Bean and Soybean and single-frame Rice observations. Its class/source confounding means held-out metrics are exploratory only.

Train the single-image crop demo:

```powershell
.\.venv\Scripts\python.exe -m agri_ml.train_kaggle_demo
```

Train the verified-UAV Rice/Pulses/Soybean model:

```powershell
.\.venv\Scripts\python.exe -m agri_ml.train_uav_multicrop --epochs 8
```
