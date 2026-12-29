# Kaggle crop-image semester demo report

Dataset: [Agriculture crop images on Kaggle](https://www.kaggle.com/datasets/aman2000jaiswal/agriculture-crop-images)

## Experiment

- Classes: Rice, Wheat, Maize, Pulses, Jute, Sugarcane, and Soybean. Pulses and Soybean use real UAV RGB images.
- Kaggle images: original Rice, Wheat, Maize, Jute, and Sugarcane folders; augmented copies were excluded. One Common Bean UAV image per distinct plot was added for Pulses and one HTP-Soy UAV image per soybean plot.
- Split: random split for Kaggle images without field IDs; known UAV plot groups remain disjoint across splits.
- Architecture: frozen ImageNet ResNet18 image encoder plus LSTM classifier.
- Sequence length: one image. No dates or repeat-field sequences are present, so temporal learning was not measured.
- Viewpoint: Kaggle images have mixed views and unverified UAV origin. Pulses and Soybean use separately verified UAV sources; cross-source accuracy is not a UAV-field benchmark.
- Sources/licenses: Kaggle lists `Other (specified in description)`; Common Bean is CC BY 4.0 and HTP-Soy is CC0. Review Kaggle terms before redistributing images.

## Results

- Held-out image accuracy: **74.5%** (51 images).
- The held-out sample is small, cross-source and not field-independent for Kaggle images; the score demonstrates the interface, not reliable deployment performance.

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| Jute | 80.0% | 66.7% | 72.7% | 6 |
| Maize | 33.3% | 16.7% | 22.2% | 6 |
| Pulses | 100.0% | 100.0% | 100.0% | 6 |
| Rice | 50.0% | 50.0% | 50.0% | 6 |
| Soybean | 100.0% | 100.0% | 100.0% | 15 |
| Sugarcane | 36.4% | 66.7% | 47.1% | 6 |
| Wheat | 100.0% | 83.3% | 90.9% | 6 |

## Limits

This is a seven-label semester-review prototype combining mixed-view Kaggle images with Common Bean and HTP-Soy UAV samples. It is not a consistently UAV-captured dataset and is not evidence of temporal monitoring. The single-image upload workflow does not link repeated dates. Do not treat the score as field-independent or deployment performance.
