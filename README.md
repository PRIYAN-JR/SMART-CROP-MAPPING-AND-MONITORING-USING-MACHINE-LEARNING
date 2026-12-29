# Smart Crop Mapping And Monitoring Using Machine Learning

A local Streamlit project for crop image classification and verified UAV data exploration. Project folder: `D:\SmartAgricultureProject`.

## Launch

Double-click `start_project.bat`, or run in PowerShell:

```powershell
Set-Location D:\SmartAgricultureProject
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

PowerShell script activation is not required.

## Website pages

- **Overview** — crop coverage, data provenance, model status, and evaluation limits.
- **Crop analysis** — upload one image and select overhead UAV or regular field-photo view to route it to the matching model, optionally save the result to a local field log, and download the CSV history.
- **Crop health** — compare dated RGB observations, review crop-specific leaf-image model outputs where available, and upload ESP32-C3 JSON Lines/CSV sensor logs for charts.

## Crop models

The active **verified-UAV CNN–LSTM** outputs **Cotton, Maize, Pulses, Rice, and Wheat**. The active regular-photo demo outputs **Maize, Pulses, Rice, Sugarcane, and Wheat**. Sorghum, Groundnut, Jute, and Soybean are excluded from active crop predictions. Their source images and original model files are retained in the project archive; an upload of an excluded crop may still be assigned one of the remaining labels, so do not use excluded crops as input.

The UAV checkpoint is restricted to five output labels in the app. The stored eight-class evaluation report predates that restriction and is not a performance estimate for the active outputs. The regular-photo demo uses mixed-view images with unverified UAV origin; it is not an all-drone model. Common Bean images are mapped to the broader Pulses label, and Cotton is a source-field-context label because its source masks label weeds rather than cotton plants.

Real repeated plot/date sequences are used for Common Bean (mapped to Pulses). One uploaded image is a single LSTM time step. Active predictions are restricted outputs from the existing checkpoints; the models have not been retrained for the reduced class lists.

### Crop-health monitoring

The **Crop health** page supports dated RGB comparisons for the active crop selectors: Cotton, Maize, Pulses, Rice, Sugarcane, and Wheat. It measures green-dominant pixel share and mean excess-green index across user-provided observations. These are transparent image-color indicators, not a health score or diagnosis.

Crop-specific, single-image general-health CNNs may exist in the archive for excluded classes, but active health selectors omit Sorghum, Groundnut, and Soybean. The Pulses classifier uses Black gram (*Vigna mungo*) images and should not be interpreted as covering every pulse crop.

The selected health sources are predominantly labeled leaf photographs, not UAV field scenes. Their predictions are not validated for aerial imagery, unseen farms, varieties, lighting, or growth stages. Most datasets do not provide field IDs; the image-level holdout may overstate generalization. Outputs retain the source classes and are not calibrated disease probabilities or severity estimates. Health inference is per-image CNN; there are no verified multi-date health sequences for a health CNN-LSTM.

Dataset sources, raw archive sizes, licenses, source labels, split methods, and exclusions are documented in `data/HEALTH_DATASET_RESEARCH.md` and `data/crop_health_manifest.csv`. The health-only source archives total about 1.71 GiB; the Sorghum UAV archive is already included once in the verified-UAV data catalog. Exact duplicate images and augmented rice copies are excluded from training; generic rice images without a health label are also excluded.

## Data and provenance

See [`data/DATASET_CATALOG.md`](data/DATASET_CATALOG.md) for source details, local counts, archive sizes/checksums, split methods, licenses, and limitations.

Health-image sources and their separate scope are cataloged in [`data/HEALTH_DATASET_RESEARCH.md`](data/HEALTH_DATASET_RESEARCH.md); per-image provenance and evaluation partitions are in `data/crop_health_manifest.csv`.

- RiGaD Rice — RGB UAV rice-seedling images, Vietnam, CC BY 4.0.
- Common Bean — RGB UAV plot images, Colombia; mapped to Pulses, CC BY 4.0.
- HTP-Soy — archived eBee/S.O.D.A. RGB UAV plot images, Indiana, USA; excluded from active crop outputs, CC0 1.0.
- WeedsGalore — UAV imagery, Germany; Maize patches are derived from pixels explicitly labeled as maize in source masks, CC BY 4.0.
- PIX4Dfields wheat — 374 original RGB images from one German field/flight; source files are not redistributed.
- ICRISAT Sorghum — archived 470 RGB UAV plot images, Patancheru, Telangana, India, CC BY 4.0.
- UGA Groundnut — archived 1,314 unique RGB UAV plot images after content deduplication; source trait labels retained, CC BY 4.0.
- CoFly Cotton — 366 RGB DJI Phantom 4 Pro UAV frames, Larissa, Greece; source weed annotations are preserved as availability metadata, CC BY 4.0.

No satellite imagery, paper figures, pseudo-RGB images, synthetic examples, or fabricated labels/coordinates/dates are used as training inputs. Source images are retained under `data/raw/uav_small/`; extracted RGB samples are under `data/images/`.

## Train again

```powershell
Set-Location D:\SmartAgricultureProject
.\.venv\Scripts\python.exe scripts\ingest_uav_class_data.py
.\.venv\Scripts\python.exe scripts\ingest_approved_uav_sources.py
.\.venv\Scripts\python.exe -m agri_ml.train_uav_eightcrop --epochs 8 --batch-size 16 --image-size 160 --seed 42
.\.venv\Scripts\python.exe agri_ml\train_kaggle_demo.py --epochs 12 --batch-size 8 --seed 42
# Optional experimental Common Bean treatment-classifier reproduction (not used for app diagnoses)
.\.venv\Scripts\python.exe -m agri_ml.train_bean_health
# Crop-health image models: download once, prepare original labeled photos, then train each available crop
.\.venv\Scripts\python.exe scripts\download_health_datasets.py
.\.venv\Scripts\python.exe scripts\prepare_crop_health_data.py
.\.venv\Scripts\python.exe agri_ml\train_crop_health.py --crop Cotton --epochs 18
.\.venv\Scripts\python.exe agri_ml\train_crop_health.py --crop Maize --epochs 18
.\.venv\Scripts\python.exe agri_ml\train_crop_health.py --crop Pulses --epochs 18
.\.venv\Scripts\python.exe agri_ml\train_crop_health.py --crop Rice --epochs 18
.\.venv\Scripts\python.exe agri_ml\train_crop_health.py --crop Wheat --epochs 18
# Optional: validation-gated fine-tuning; retains existing weights unless validation improves
.\.venv\Scripts\python.exe -m agri_ml.refine_crop_health --crop Rice --epochs 10 --patience 3 --batch-size 16
# Optional: select horizontal-flip test-time inference using validation scores
.\.venv\Scripts\python.exe -m agri_ml.select_crop_health_tta
```

The downloaded source archives are already stored under `data/raw/uav_small/`. `scripts/download_approved_uav_sources.py` verifies each archive by its published size and MD5 before extraction.

## Outputs

- `models/uav_activefivecrop_cnn_lstm.pt` — active five-label verified-UAV CNN–LSTM output checkpoint, generated by the training command.
- `outputs/uav_activefivecrop_evaluation.json` — active-model evaluation, split counts, training history, and limitations after retraining.
- `data/uav_activefivecrop_manifest.csv` — active five-crop image provenance and train/validation/test records after retraining.
- `data/uav_new_three_crop_manifest.csv` — Sorghum, Groundnut, and Cotton provenance records.
- `models/kaggle_crop_demo_cnn_lstm.pt` — five-label regular-photo demo model after retraining; the current archived checkpoint still has its original labels, which the app masks.
- `outputs/bean_health_evaluation.json` — evaluation of the experimental Common Bean treatment classifier (not used for app diagnoses).
- `data/bean_health_manifest.csv` — original Common Bean treatment labels and year-grouped splits for that evaluation.
- `models/{cotton,groundnut,maize,pulses,rice,wheat}_health_cnn.pt` and matching `outputs/*_health_evaluation.json` — crop-specific leaf-image health models and held-out metrics; the app uses only models that beat their majority baselines.
- `models/soybean_health_cnn.pt` and `outputs/soybean_health_evaluation.json` — existing Soybean health-category model.
- `models/sorghum_health_cnn.pt` and `outputs/sorghum_health_evaluation.json` — six-category Sorghum disease specialist; 93.2% image-level held-out score, no Healthy category, not counted as general health coverage.
- `data/crop_health_manifest.csv` — per-image labels, source links, archive, license, country, hashes, and evaluation split for health training.
- `data/sorghum_uav_nitrogen_reference.csv` — source Sorghum lab measurements by season/date; image and plot IDs are intentionally blank because no reliable mapping is supplied.
- `outputs/sorghum_uav_nitrogen_mapping_audit.json` — file-count and filename-ID audit explaining why no Sorghum nitrogen image model is trained.
- `outputs/predictions.csv` — optional Crop analysis history. Each row separates the app's local prediction timestamp from the observation date entered by the user; unprovided field names and dates remain blank. Class probability scores are retained as JSON in the CSV.
- `data/raw/health_datasets/download_manifest.json` — verified archive sizes and SHA-256 hashes.
- `data/raw/health/sorghum_disease_mendeley/Sorghum_Disease_Image_Dataset.zip` — 7,167-image Sorghum disease-only archive (CC BY 4.0); `dataset_source.json` and `prepared_manifest_summary.json` record source, size, hash, labels, duplicate removal, and splits. Extracted source images are under `data/health_images/Sorghum/`.

## ESP32-C3 sensor node

The Arduino sketch at `firmware/esp32_c3_sensor_node/esp32_c3_sensor_node.ino` samples the DHT22, analog soil-moisture output, and analog light-module output every 2.5 seconds. It writes one JSON record per sample to USB serial at 115200 baud. Install the ESP32 board package and the `DHTesp` Arduino library, upload the sketch, and save the Serial Monitor output as `.jsonl` or `.txt`; upload that log on the **Crop health** page to chart it. Soil and light values remain raw ADC counts until calibrated. The sketch assumes the light sensor exposes an analog `AO` output.

The DHT22 module specifications provided for this board require at least 3.5 V. The sketch powers it from 5 V; connect its `OUT` through a bidirectional logic-level shifter to GPIO 4. Never connect a possible 5 V output directly to ESP32-C3 GPIO. The soil sensor output goes to GPIO 1 and the analog light output to GPIO 2; keep both outputs at or below 3.3 V. See the firmware README for the wiring and board setup.

The archived eight-class holdout score was **99.9%**, but it is exploratory and highly source-confounded. It does not measure the current restricted five-label output or field-deployment accuracy. No Indian-field validation has been performed.






Health data-source assessment is documented in [data/HEALTH_DATASET_RESEARCH.md](data/HEALTH_DATASET_RESEARCH.md), including the Sorghum disease-only specialist and why it is not counted as general-health coverage.

