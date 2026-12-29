# Crop-health dataset selection and limitations

This health-classifier experiment was added alongside the project's separate UAV crop-mapping pipeline. The existing mapping model remains UAV-based. Health photos below are labeled leaf close-ups or field-captured images according to each source; they are not presented as UAV training data unless a source explicitly identifies them as UAV. The project keeps original labels, source URLs, license, image identifiers, SHA-256 hashes, and split information in `data/crop_health_manifest.csv`.

## Selected sources

| Project crop | Dataset and source | Images considered | Source labels used | Country | Archive size | License | Notes |
|---|---|---:|---|---|---:|---|---|
| Cotton | [Cotton Leaf Image Dataset for Disease Classification](https://data.mendeley.com/datasets/t9hgvk2h9p/1) | 1,373 source files / 1,149 unique retained | Alternaria Leaf Spot, Bacterial Blight, Fusarium Wilt, Healthy Leaf, Verticillium Wilt | Not specified in dataset listing | 60,910,234 bytes | CC BY 4.0 | Original images archive; no UAV provenance verified. |
| Groundnut | [Groundnut plant leaf images for classification and detection](https://data.mendeley.com/datasets/22p2vcbxfk/3) | 10,360 source files / 10,351 unique retained | Healthy, early/late leaf spot, early rust, rust, nutrition deficiency | Koppal, Karnataka, India | 117,033,315 bytes | CC BY 4.0 | Official train/test folders are preserved; validation is selected from the training portion. |
| Maize | [MLD: Multi-Class Maize Leaf Disease Image Dataset](https://data.mendeley.com/datasets/3myfctrgk3/1) | 1,996 source files / 1,933 unique retained | Healthy, Leaf Blight, Gray Spot, Fall Armyworm | Bangladesh | 27,340,926 bytes | CC BY 4.0 | No official field-group IDs; exact duplicates are removed before stratified image splits. |
| Rice | [Rice Leaf and Crop Disease Detection Dataset](https://data.mendeley.com/datasets/g7tcwvshff/1) | 1,923 original files / 1,860 unique retained | Bacterial Leaf Blight, Healthy, Blast, Tungro | Not specified in dataset listing | 976,965,280 bytes | CC BY 4.0 | Only folders spelled `orginal`/`original` are used. All augmented copies and the generic `Rice` class are excluded. |
| Pulses (Black gram) | [Blackgram Plant Leaf Disease Classification](https://github.com/ai-agriculture-circuits-and-systems/blackgram_plant_leaf_disease_classification) | 1,007 | Healthy, Anthracnose, Leaf Crinkle, Powdery Mildew, Yellow Mosaic | Not specified in repository | 114,406,358 bytes | CC BY 4.0 | Black gram (*Vigna mungo*) is the actual pulse species; it represents the project's broader Pulses selector only. |
| Wheat | [Wheat nitrogen deficiency and leaf rust image dataset](https://data.mendeley.com/datasets/th422bg4yd/1) | 1,459 source files / 1,389 unique retained | Healthy/control, Leaf Rust, Nitrogen Deficient | India (IARI source) | 535,468,826 bytes | CC BY 4.0 | Publisher-provided train/validation/test folders are preserved. `control` maps to Healthy; `diseased` maps to Leaf Rust as supported by the archive's `labels.txt`. |
| Soybean | [MH-SoyaHealthVision](https://data.mendeley.com/datasets/hkbgh5s3b7/1), existing project source | 2,835 | Healthy, Mosaic disease, Rust disease, Pest attack | Maharashtra, India | Existing download | CC BY 4.0 | Existing UAV subset and model are retained. Source does not provide field IDs for grouping. |
| Sorghum | [Sorghum Disease Image Dataset](https://data.mendeley.com/datasets/fgb3cmfrg2/1) | 7,167 JPEGs / 7,159 unique retained | Anthracnose and Red Rot, Cereal Grain molds, Covered Kernel smut, Head Smut, loose smut, Rust | Not specified | 1,374,330,946 bytes | CC BY 4.0 | Disease-only archive; no Healthy class. Trained as a separate six-disease specialist, not as the general Sorghum health model. |

The selected health training packages (seven compressed archive files, including two Wheat archives) plus their recorded checksums total **1,832,124,939 bytes (about 1.71 GiB)**. The Sorghum disease-only archive adds **1,374,330,946 bytes (about 1.28 GiB)**. Together these downloads are about **2.99 GiB**, below the user's 10 GB limit. The combined health-training manifest contains **27,665 image records**, including 7,159 Sorghum images after exact-hash deduplication; 8 identical files were excluded from the Sorghum source. Rice's compressed archive includes augmented and generic-class content, but only its labeled original health folders are extracted for training.

## Sorghum source reviewed but not used for health training

The [ICRISAT UAV RGB Sorghum nitrogen dataset](https://zenodo.org/records/13733947) (CC BY 4.0) is already present once at `data/raw/uav_small/sorghum_icrisat/sorghum_uav_rgb.zip`; its archive is 1,876,000,868 bytes (MD5 `f538c2f722a3444a201330a48eadf8fa) and contains 470 RGB plot images with 470 measured biomass-N rows across the 2021–22 and 2022–23 seasons. It is used by the separate UAV crop-mapping source collection, but not for health or nitrogen model training. The CSVs contain no filename key; the 2021 training CSV has 153 rows while images are numbered across IDs 0–161 with nine gaps. Counts do not justify assigning row *i* to a filename. The accompanying preparation script fails closed; no nitrogen labels, dates, or temporal sequences are guessed.

The downloaded [Sorghum Disease Image Dataset](https://data.mendeley.com/datasets/fgb3cmfrg2/1) contains six disease categories and no healthy class. The archive was exact-hash deduplicated and split by image (70/15/15; no field IDs). A separate disease-only specialist achieved 93.2% held-out accuracy (1,074 images) versus a 33.2% majority baseline. It is available only as a comparison among those six source labels; the app does not count it as an eighth general-health classifier and it cannot assess healthy plants. A separate 2024 study reports healthy, drought-stressed, and charcoal-rot sorghum field images, but its CyVerse tarball returned a human-verification gateway in this environment, so that archive was not downloaded or used.

## Final model results

These are held-out image-level accuracy scores on this project's final deduplicated manifest. They are not UAV field-deployment estimates. Groundnut and Wheat retain publisher-provided test folders; for Groundnut the validation set is carved from the publisher's training folder. Other new datasets use stratified random image splits after duplicate removal. Soybean keeps its existing image-level split.

| Crop | Test images | Accuracy | Majority baseline | App use |
|---|---:|---:|---:|---|
| Cotton | 173 | 89.6% | 27.7% | Active; validation-selected flip TTA and fine-tuned weights |
| Groundnut | 2,451 | 91.7% | 16.7% | Active; validation-selected flip TTA |
| Maize | 290 | 94.5% | 28.6% | Active |
| Pulses (Black gram) | 152 | 94.1% | 23.0% | Active |
| Rice | 279 | 87.8% | 41.6% | Active; validation-selected flip TTA |
| Soybean | 426 | 97.7% | 35.2% | Active |
| Wheat | 218 | 87.6% | 54.6% | Active; single-image inference selected on validation |
| Sorghum | 1,074 | 93.2% | 33.2% | Disease-only specialist; not general health monitoring (no healthy category) |

## Training and inference refinement

Cotton was fine-tuned from its existing ResNet-18 using augmentation and the original train/validation split. The candidate was promoted only after validation improved (92.5% to 94.8% with horizontal-flip test-time augmentation); its held-out test score rose from 87.9% to 89.6%. Groundnut and Rice use horizontal-flip test-time augmentation selected on validation; their held-out scores changed from 90.9% to 91.7% and 86.4% to 87.8%, respectively. The same validation-only check selected no flip for Maize, Pulses, Soybean, or Wheat. Additional fine-tuning candidates for Rice (80.4% best validation) and Wheat (89.4%) did not beat the saved model validation references (85.4% and 92.6%); both original checkpoints were retained. Model selection did not use test accuracy. These changes are recorded in the individual JSON evaluation reports.

## Evaluation limits

These are per-crop image classifiers trained from source-folder labels. They do not predict disease severity, treatment, yield, or field-level health. A leaf-photo classifier trained with handheld/close-up imagery is not validated for aerial/UAV frames or for other farms, varieties, devices, lighting, or growth stages. Where a dataset does not include verified plot/field IDs, the holdout is image-level and may overstate generalization. The app enables a trained model only if its held-out score exceeds the test-set majority-class baseline; the score is not a calibrated disease probability.

No crop class, health state, location, date, or temporal sequence is invented. The Sorghum page can chart source lab-N sample averages by date, but those values are not joined to images or repeated plots. Disease diagnosis stays unavailable until a healthy-labeled source is verified.

## Sugarcane leaf-health images (added 2026-10-09)

- Source: [Sugarcane Leaf Disease Dataset, Mendeley Data v1](https://data.mendeley.com/datasets/9424skmnrk/1), DOI `10.17632/9424skmnrk.1`.
- Publisher describes 2,569 smartphone RGB `.jpg` photos collected in Maharashtra, India, in five source categories: `Healthy`, `Mosaic`, `RedRot`, `Rust`, and `Yellow`. No UAV/drone capture is claimed.
- License: CC BY 4.0. Credit: Swapnil Daphal and Sanjay Koli, *Sugarcane Leaf Disease Dataset*, Mendeley Data (2022), DOI above.
- Publisher archive: `data/raw/health/sugarcane/Sugarcane_Leaf_Disease_Dataset.rar`; size 167,727,696 bytes. The installed folder contains 2,521 decodable image files; the difference from the publisher's stated total is retained as a source/package discrepancy and not filled with synthetic records.
- Images are stratified into train/validation/test at image level (seed 42, approximately 70/15/15). The source supplies no field/plot identifiers, dates, or source split, so this is not a field-safe or temporal evaluation. Duplicate-content removal was not performed for this source.
- This is a leaf-photo demo classifier. It does not estimate disease severity, is not validated on UAV scenes or new farms, and its score is not calibrated. The model classes retain source labels without relabeling.
