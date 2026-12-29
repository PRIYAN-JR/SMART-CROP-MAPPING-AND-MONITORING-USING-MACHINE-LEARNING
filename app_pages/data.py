from pathlib import Path
import re

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from agri_ml.supported_crops import ACTIVE_CROPS, ACTIVE_REVIEW_CROPS

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"
ADDITIONAL_MANIFEST = ROOT / "data" / "uav_additional_crop_manifest.csv"
NEW_CROPS_MANIFEST = ROOT / "data" / "uav_new_three_crop_manifest.csv"
WEEDS_ROOT = ROOT / "data" / "segmentation" / "weedsgalore" / "weedsgalore-dataset"


def active_manifest_csv(path: Path) -> bytes:
    data = pd.read_csv(path, keep_default_na=False)
    if "label" in data:
        data = data[data["label"].isin(ACTIVE_CROPS)]
    return data.to_csv(index=False).encode("utf-8")

st.title("Data library")
st.caption("Inspect verified UAV observations, source metadata, and separate semester-demo images.")
with st.container(horizontal=True):
    if MANIFEST.is_file():
        st.download_button("Download active UAV provenance",active_manifest_csv(MANIFEST),file_name="uav_image_manifest.csv",mime="text/csv")
    if ADDITIONAL_MANIFEST.is_file():
        st.download_button("Download active added-crop provenance",active_manifest_csv(ADDITIONAL_MANIFEST),file_name="added_uav_crop_manifest.csv",mime="text/csv")
    if NEW_CROPS_MANIFEST.is_file():
        st.download_button("Download active Cotton provenance",active_manifest_csv(NEW_CROPS_MANIFEST),file_name="active_cotton_uav_manifest.csv",mime="text/csv")
    if (ROOT/"data"/"kaggle_demo_manifest.csv").is_file():
        st.download_button("Download active regular-photo manifest",active_manifest_csv(ROOT/"data"/"kaggle_demo_manifest.csv"),file_name="regular_photo_demo_manifest.csv",mime="text/csv")

if MANIFEST.is_file():
    frame = pd.read_csv(MANIFEST, keep_default_na=False)
else:
    frame = pd.DataFrame()
if ADDITIONAL_MANIFEST.is_file():
    extra = pd.read_csv(ADDITIONAL_MANIFEST, keep_default_na=False)
    frame = pd.concat([frame, extra], ignore_index=True, sort=False)
if NEW_CROPS_MANIFEST.is_file():
    new_crops = pd.read_csv(NEW_CROPS_MANIFEST, keep_default_na=False)
    frame = pd.concat([frame, new_crops], ignore_index=True, sort=False)

if not frame.empty:
    frame = frame[frame["label"].isin(ACTIVE_CROPS)].copy()

if frame.empty:
    st.info("No crop-image manifest is available yet.")
else:
    filters = st.columns(2)
    sources = sorted(frame["source_dataset"].dropna().unique())
    source = filters[0].selectbox("Dataset", ["All datasets", *sources])
    labels = sorted(x for x in frame["label"].astype(str).unique() if x.strip())
    label = filters[1].selectbox("Mapped crop label", ["All labels", "Unmapped", *labels])
    view = frame.copy()
    if source != "All datasets":
        view = view[view["source_dataset"] == source]
    if label == "Unmapped":
        view = view[view["label"].astype(str).str.strip().eq("")]
    elif label != "All labels":
        view = view[view["label"] == label]

    st.metric("Matching image records", f"{len(view):,}")
    display_columns = [c for c in ["source_dataset", "source_country", "label", "original_label", "observed_at", "field_group_id", "image_path", "license"] if c in view]
    st.dataframe(view[display_columns].head(500), hide_index=True)
    if len(view) > 500:
        st.caption("Showing the first 500 matching records. Download the provenance manifests above for complete source records.")

    candidates = view[view["image_path"].astype(str).map(lambda p: (ROOT / p).is_file())]
    if not candidates.empty:
        st.subheader("Image preview")
        choice = st.selectbox("Choose an image record", candidates.index.tolist(), format_func=lambda i: str(candidates.loc[i, "image_path"]))
        row = candidates.loc[choice]
        st.image(str(ROOT / row["image_path"]), caption=f"{row['source_dataset']} · source label: {row['original_label']} · mapped: {row['label'] or 'unmapped'}", width="stretch")

st.divider()
st.subheader("Maize and weed segmentation data")
if not WEEDS_ROOT.is_dir():
    st.info("The optional maize segmentation dataset has not been extracted.")
else:
    dates = sorted(p.name for p in WEEDS_ROOT.iterdir() if p.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.name))
    date_counts = []
    for date in dates:
        folder = WEEDS_ROOT / date
        rgb_paths = {p.name[:-6] for p in (folder / "images").glob("*_R.png")}
        rgb_paths &= {p.name[:-6] for p in (folder / "images").glob("*_G.png")}
        rgb_paths &= {p.name[:-6] for p in (folder / "images").glob("*_B.png")}
        masks = [p for p in (folder / "semantics").glob("*.png") if not p.name.endswith(".aux.xml")]
        date_counts.append({"Observation date": date, "RGB band triplets": len(rgb_paths), "Semantic masks": len(masks)})
    st.dataframe(pd.DataFrame(date_counts), hide_index=True)
    st.caption("The RGB view combines the source's 16-bit R, G, and B bands with per-image contrast scaling. Red-edge and near-infrared bands are preserved. Dates alone do not prove repeated field-tile identity, so these masks are not treated as temporal classifier sequences.")

    if dates:
        date = st.selectbox("Maize sample date", dates)
        image_dir = WEEDS_ROOT / date / "images"
        red_paths = sorted(image_dir.glob("*_R.png"))
        if red_paths:
            sample = red_paths[0].name[:-6]
            channels = []
            for band in ("R", "G", "B"):
                array = np.asarray(Image.open(image_dir / f"{sample}_{band}.png"), dtype=np.float32)
                low, high = np.percentile(array, [1, 99])
                scaled = np.clip((array - low) / max(float(high - low), 1.0) * 255, 0, 255).astype(np.uint8)
                channels.append(Image.fromarray(scaled, mode="L"))
            st.image(Image.merge("RGB", channels), caption=f"Actual RGB band composite · {date} · {sample}", width="stretch")
            mask = WEEDS_ROOT / date / "semantics" / f"{sample}.png"
            if mask.is_file():
                st.image(str(mask), caption="Matching source semantic annotation", width="stretch")

st.divider()
st.subheader("Active verified UAV crop sources")
st.markdown("- **Wheat:** 374 original JPEG frames from one senseFly S.O.D.A. RGB flight (Rostock, Germany; 18 May 2018). GPS and date are read from original EXIF. The publisher permits personal/professional training; the files are not redistributed. [PIX4D source and use terms](https://support.pix4d.com/hc/en-us/articles/360026884111).\n- **Maize:** 154 RGB patches sampled from pixels explicitly labeled as maize in the four-date WeedsGalore UAV semantic masks (Germany, CC BY 4.0). Each patch retains its original tile/date and source split. [WeedsGalore project](https://github.com/GFZ/weedsgalore).\n- **Cotton:** RGB UAV field scenes from Larissa, Greece (CC BY 4.0). The study labels the field as cotton and marks weeds; the annotations do not label cotton plants pixel by pixel. [Zenodo record](https://zenodo.org/records/6697343) · [source project](https://github.com/CoFly-Project/CoFly-WeedDB).\n\nSorghum and Groundnut source manifests remain archived but are excluded from the active crop list.")

st.divider()
st.subheader("Separate Kaggle semester-demo images")
DEMO_MANIFEST = ROOT / "data" / "kaggle_demo_manifest.csv"
if DEMO_MANIFEST.is_file():
    demo = pd.read_csv(DEMO_MANIFEST)
    st.warning(
        "The active regular-photo demo uses Rice, Wheat, Maize, and Sugarcane images with mixed viewpoints and unverified UAV origin. "
        "Pulses uses verified UAV RGB images from a separate dataset. Jute and Soybean are excluded from active predictions."
    )
    st.markdown("Sources: [Agriculture crop images on Kaggle](https://www.kaggle.com/datasets/aman2000jaiswal/agriculture-crop-images) and [Common Bean UAV dataset](https://zenodo.org/records/20544633)")
    demo = demo[demo["label"].isin(ACTIVE_REVIEW_CROPS)]
    summary = demo.groupby(["label", "split"], as_index=False).size().rename(columns={"size": "Images"})
    st.dataframe(summary, hide_index=True)
    st.caption("Original Kaggle images are included; augmented copies are excluded. The active review model omits Jute and Soybean outputs. Pulses uses one real UAV image per plot in this single-image demo.")
    demo_paths = demo[demo["image_path"].astype(str).map(lambda path: (ROOT / path).is_file())]
    if not demo_paths.empty:
        selected = st.selectbox(
            "Preview a Kaggle demo image",
            demo_paths.index.tolist(),
            format_func=lambda i: f"{demo_paths.loc[i, 'label']} · {Path(demo_paths.loc[i, 'image_path']).name}",
        )
        row = demo_paths.loc[selected]
        st.image(str(ROOT / row["image_path"]), caption=f"Kaggle demo · {row['label']} · {row['split']} split", width="stretch")
else:
    st.info("The separate Kaggle demo manifest is not available yet.")
