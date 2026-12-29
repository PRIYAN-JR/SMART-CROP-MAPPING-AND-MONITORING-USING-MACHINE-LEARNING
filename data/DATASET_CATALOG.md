# Dataset catalog

All local paths are under `D:\SmartAgricultureProject`. The manifests preserve dataset identity, original source labels, source image IDs, dates/coordinates where the dataset gives a direct per-image mapping, source splits, and license terms. No satellite images, paper figures, pseudo-RGB inputs, synthetic examples, or fabricated metadata are used by the verified-UAV classifier.

## Verified UAV images used by the eight-class model

| Source dataset | Model label | UAV evidence and location | Input type | Temporal/metadata coverage | Local model samples | Terms | Source |
|---|---|---|---|---|---:|---|---|
| RiGaD Rice | Rice | UAV rice-seedling imagery; Vietnam | RGB | No verified field/date sequence in installed labels | 2,804 | CC BY 4.0 | [Zenodo 11658969](https://zenodo.org/records/11658969) |
| Common Bean RGB | Pulses (mapped from Common Bean) | RGB UAV plot imagery; Colombia | RGB | Plot/date observations across 2022–2024; grouped by field/date | 804 | CC BY 4.0 | [Zenodo 20544633](https://zenodo.org/records/20544633) |
| HTP-Soy | Soybean | eBee UAV with S.O.D.A. RGB camera; Indiana, USA | RGB JPG plot images | 2018-07-02, 2018-07-06, 2018-07-12; 96 plots | 1,728 source images; one image per plot/date used | CC0 1.0 | [Purdue repository](https://doi.org/10.4231/ZAD3-MG98) |
| WeedsGalore | Maize | UAV imagery; Germany | 16-bit R/G/B plus red-edge/NIR | Four source dates; official tile split retained | 154 RGB patches from source maize-mask pixels | CC BY 4.0 | [Official project](https://github.com/GFZ/weedsgalore) |
| PIX4Dfields wheat RGB | Wheat | senseFly S.O.D.A. UAV field flight near Rostock, Germany | Original RGB JPG | One flight; EXIF date 2018-05-18 and GPS retained | 374 original frames | Personal/professional training terms; do not redistribute source files | [PIX4D dataset and terms](https://support.pix4d.com/hc/en-us/articles/360026884111) |
| ICRISAT Sorghum RGB UAV | Sorghum | UAV-derived plot imagery from ICRISAT, Patancheru, Telangana, India | RGB PNG | Source folders cover rabi 2021–22 Train/Test1 and rabi 2022–23 Test2. Source CSVs contain dates/N measurements, but do not explicitly map rows to image filenames/plot IDs; no dates or sequences are attached to individual images. | 470 | CC BY 4.0 | [Zenodo 13733947](https://zenodo.org/records/13733947) |
| UGA Peanut/Groundnut | Groundnut | UAV plot images from University of Georgia breeding plots, Georgia, USA | True RGB only; nDSM and pseudo-RGB excluded | 2022 growing season; no per-image capture dates or verified plot IDs | 1,314 unique RGB images after exact pixel-content deduplication | CC BY 4.0 | [Zenodo 17274013](https://zenodo.org/records/17274013) |
| CoFly-WeedDB | Cotton | DJI Phantom 4 Pro UAV over a cotton field in Larissa, Greece; approximately 5 m | Original RGB frames; overlays/masks excluded as inputs | Filenames directly encode GPS and timestamp; one flight/date (2019-07-03). Spatial blocks are derived from GPS for splitting, not claimed plot IDs. | 366 | CC BY 4.0 | [Zenodo 6697343](https://zenodo.org/records/6697343) · [official project](https://github.com/CoFly-Project/CoFly-WeedDB) |

The three newly approved archive downloads totaled **3,497,814,480 bytes (about 3.50 GB)**. Each completed archive matched the published byte size and MD5 checksum before extraction:

| Added source | Downloaded archive | MD5 |
|---|---:|---|
| ICRISAT Sorghum | 1,876,000,868 bytes | `f538c2f722a3444a201330a48eadf8fa` |
| UGA Peanut/Groundnut | 423,033,290 bytes | `8b19b06876388f6f9d32c4519ba668d4` |
| CoFly Cotton | 1,198,780,322 bytes | `006db24a62311a9bdf5636b92a8c0da3` |

The CoFly archive contains 366 RGB flight frames and 201 paired weed masks. All 366 RGB images are used as cotton-field-context samples; the masks annotate weed species, not cotton plants. This is not a per-pixel cotton annotation. The Groundnut archive has 2,482 RGB entries across growth-habit and mainstem-prominence tasks; exact pixel duplicates were merged into 1,314 unique records, and source trait labels/fold paths remain in the manifest. Sorghum has 470 true images after excluding macOS metadata files. Its source season/date/N CSVs are preserved in the ZIP, but because those rows do not identify image filenames or plot IDs, date and N values are not assigned to individual image records.

## Training and split records

The eight-class model and evaluation are saved as `models/uav_eightcrop_cnn_lstm.pt` and `outputs/uav_eightcrop_evaluation.json`. The exact merged inputs and assigned partitions are recorded in `data/uav_eightcrop_manifest.csv`; new-source provenance is also available in `data/uav_new_three_crop_manifest.csv`.

- Sorghum source `Train` is used for model training, `Test1` for validation, and the independent later-season `Test2` for test. No Sorghum field/plot sequences are inferred.
- Groundnut source test-folder images remain held out for test; train-folder images are divided deterministically into train and validation. Duplicate pixels are kept within one split.
- Cotton is split by coarse spatial blocks derived from source GPS, keeping nearby flight frames together. It is a spatial holdout within one field/flight, not a held-out field test.
- Existing field/date grouping for Common Bean and Soybean remains; the maize source tile split and wheat spatial blocks are also kept.

Common Bean (mapped to Pulses) and HTP-Soy provide real repeated plot/date sequences used by the LSTM. Sorghum has multiple seasons in the source archive, but no image-ID-to-date/plot mapping is supplied in the extracted metadata; Groundnut has no per-image dates; Cotton is one flight/date. Those datasets are single-frame sequences. A single uploaded image also runs as one LSTM step.

## Eight-class model coverage and review-only labels

The UAV model predicts **Cotton, Groundnut, Maize, Pulses, Rice, Sorghum, Soybean, and Wheat**. The project’s separate review demo has seven labels: Rice, Wheat, Maize, Pulses, Jute, Sugarcane, and Soybean. Jute and Sugarcane remain demo-only because a downloadable UAV dataset with clear crop labels and reuse terms was not verified. Kaggle images in the review demo have mixed viewpoints and unverified UAV origin; they are not used by the verified-UAV model.

## Evaluation limits

The current test score is **99.9% over 1,284 sequences**, with exact per-class metrics in `outputs/uav_eightcrop_evaluation.json`. Treat it as a software demonstration of the pipeline, not as crop-recognition accuracy: each crop class is dominated by a distinct source, country, camera, and capture style, so the model can classify dataset appearance. Cotton is a field-scene context label, not plant segmentation. Sorghum is the only one of the three new sources located in India. The combined model has not been validated on Indian field deployments or held-out Indian farms.

The CNN encoder used generic ImageNet-pretrained ResNet-18 weights; it did not use the separate Kaggle review model. Temporal learning is supported only where repeated plot IDs and dates exist in the source metadata.

## Crop-health experiment

The Common Bean UAV set supplies repeated RGB plot clips from disease-evaluation trials in Colombia. Its metadata distinguishes non-inoculated controls, CBB-inoculated plots, and an unsuccessful ALS treatment in 2022. Only control and CBB-treatment records were retained for an exploratory plot-sequence classifier; ALS records were excluded. The full 2024 season was held out, while 2022–2023 were used for training and validation. The classifier reached 49.1% on 108 2024 plots, below a 66.7% majority-class baseline, so it is not used for uploaded-image diagnoses. Its labels represent assigned treatment, not confirmed infection or severity.

The Streamlit **Crop health** page instead reports simple, transparent RGB indicators (green-dominant pixel share and mean excess-green index) for user-supplied observations of the same field view. These can help demonstrate date-to-date visual comparison; lighting, camera, crop stage, weeds, shadows, and framing affect the measurements. They are not a trained or calibrated crop-health score. Source dataset: [Common Bean RGB UAV Imagery Dataset](https://zenodo.org/records/20544633).

### Indian Soybean UAV health categories (new)

The source is [MH-SoyaHealthVision, Mendeley Data](https://data.mendeley.com/datasets/hkbgh5s3b7/1), DOI `10.17632/hkbgh5s3b7.1`, CC BY 4.0. It includes ground-leaf imagery and a separate UAV imagery subset from Maharashtra, India; only the four UAV class archives (Healthy, Mosaic, Rust, Pest Attack) are downloaded for this project. Leaf photographs are excluded. A crop-specific Soybean category classifier is trained from these image folders. Its holdout is image-level rather than field-safe because verified field identifiers are not available, and it predicts source categories rather than disease severity. This source has no per-image multi-date tracking, so it does not provide a Soybean temporal health sequence.

Health monitoring is selectable for all eight crop labels, but the RGB date-comparison indicators are not ground-truth health labels. The Soybean model is not applied to the other seven crops. No health diagnoses are claimed for those crops without matching verified UAV health annotations.
