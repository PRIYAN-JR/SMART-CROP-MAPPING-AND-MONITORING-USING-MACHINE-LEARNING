from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms
from agri_ml.supported_crops import ACTIVE_CROPS

ROOT = Path(__file__).resolve().parents[1]
CROPS = list(ACTIVE_CROPS)
SLUGS = {crop: crop.lower().replace(" ", "_").replace("(", "").replace(")", "") for crop in CROPS}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMAGE_TRANSFORM = transforms.Compose([transforms.Resize(192), transforms.CenterCrop(160), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def model_info(crop: str) -> dict:
    slug = SLUGS[crop]
    model_path = ROOT / "models" / f"{slug}_health_cnn.pt"
    report_path = ROOT / "outputs" / f"{slug}_health_evaluation.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    accuracy, baseline = float(report.get("test_accuracy", 0)), float(report.get("majority_class_baseline", 1))
    trained = model_path.is_file() and bool(report)
    covers_general_health = bool(report.get("general_health_coverage", True))
    return {"model_path": model_path, "report_path": report_path, "report": report, "trained": trained,
            "active": trained and covers_general_health and accuracy > baseline}


@st.cache_resource
def load_health_model(path: str, classes: tuple[str, ...], modified_ns: int):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def rgb_green_metrics(image: Image.Image) -> tuple[float, float]:
    rgb = np.asarray(image.convert("RGB").resize((512, 512)), dtype=np.float32)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    dominant = (green > red * 1.03) & (green > blue * 1.03) & (green > 40)
    share = float(dominant.mean() * 100)
    excess = float(((2 * green - red - blue) / (red + green + blue + 1)).mean())
    return share, excess


def fertilizer_guidance(crop: str, label: str) -> tuple[str, str]:
    """Return conservative fertilizer guidance for a source model category."""
    normalized = label.casefold()
    if "healthy" in normalized or "control (non-inoculated)" in normalized:
        return (
            "No disease fertilizer is indicated",
            "Maintain balanced nutrition using a soil-test-based recommendation for this crop.",
        )
    if "nitrogen deficient" in normalized or "nitrogen deficiency" in normalized:
        return (
            "Nitrogen fertilizer only if confirmed",
            f"This {crop} model category suggests nitrogen deficiency. Confirm with a soil or plant test; if confirmed, a nitrogen source such as urea may be used at the locally recommended crop-stage rate. Do not set the dose from the image alone.",
        )
    if "nutrition deficiency" in normalized or "deficien" in normalized:
        return (
            "Identify the missing nutrient first",
            "This label does not identify a specific nutrient. Use soil or plant testing, then apply only the nutrient and crop-specific rate recommended locally; avoid a blanket fertilizer dose.",
        )
    if any(term in normalized for term in ("fall armyworm", "pest attack", "insect")):
        cause = "insect pest"
    elif any(term in normalized for term in ("mosaic", "tungro", "leaf crinkle", "virus")):
        cause = "viral disease"
    elif "bacterial" in normalized:
        cause = "bacterial disease"
    elif any(term in normalized for term in ("rust", "mildew", "anthracnose", "blast", "spot", "wilt", "rot", "smut", "mold", "mould", "blight")):
        cause = "fungal or fungus-like disease category"
    else:
        cause = "uncertain disease category"
    return (
        "No fertilizer cures this category",
        f"The model label is a {cause}. Fertilizer will not cure the infection or pest. Keep nutrition balanced according to a soil test, and confirm the diagnosis with a local agricultural expert for appropriate disease or pest management.",
    )


infos = {crop: model_info(crop) for crop in CROPS}

st.markdown("""<style>
.health-hero{display:grid;grid-template-columns:minmax(0,1fr) 265px;align-items:center;gap:1rem;overflow:hidden;padding:clamp(1.35rem,3vw,2.25rem);margin:.3rem 0 1.35rem;border:1px solid #d9e9df;border-radius:26px;background:radial-gradient(ellipse at 95% 5%,rgba(132,191,157,.23),transparent 36%),linear-gradient(125deg,#eff8f7 0%,#edf6ee 58%,#e2f0e8 100%);box-shadow:0 16px 40px rgba(28,76,54,.1)}
.health-kicker{font-size:.7rem;letter-spacing:.16em;font-weight:750;color:#37805b;text-transform:uppercase;margin-bottom:.65rem}
.health-hero h1{font-size:clamp(1.7rem,3vw,2.5rem);line-height:1.14;letter-spacing:-.035em;color:#123d2e;margin:0;font-weight:780}
.health-hero p{color:#526b5e;font-size:1rem;line-height:1.65;max-width:680px;margin:.8rem 0 0}
.health-art{width:100%;height:155px;display:block}
.health-section-note{color:#60756a;font-size:.96rem;margin-top:-.45rem;margin-bottom:1rem}
@media(max-width:720px){.health-hero{grid-template-columns:1fr;padding:1.35rem}.health-art{height:120px;max-width:330px;margin:.2rem auto 0}}
</style>
<section class="health-hero"><div><div class="health-kicker">Field intelligence · crop condition</div><h1>CROP HEALTH MONITORING</h1></div><svg class="health-art" viewBox="0 0 320 180" role="img" aria-label="Crop leaf with a health monitoring signal"><defs><linearGradient id="healthLeaf" x2="1" y2="1"><stop stop-color="#95c878"/><stop offset="1" stop-color="#29714f"/></linearGradient></defs><rect x="18" y="14" width="284" height="152" rx="24" fill="#dceee2"/><path d="M160 142C150 105 128 74 81 45M160 143c8-42 37-74 84-99" fill="none" stroke="#286947" stroke-width="6" stroke-linecap="round"/><path d="M93 53c-29 1-40 17-35 38 23 4 41-5 47-26M135 98c-29-2-43 12-42 32 24 7 43-1 52-21M228 52c27 2 38 18 31 38-23 4-40-6-46-26M190 100c28-4 42 10 42 30-23 8-42 1-53-18" fill="url(#healthLeaf)" stroke="#d8ebb9" stroke-width="2"/><path d="M54 143h62l14-19 16 34 18-25 14 10h92" fill="none" stroke="#2b7951" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/><circle cx="270" cy="143" r="5" fill="#81b45d"/></svg></section>""",unsafe_allow_html=True)

coverage = []
for crop, info in infos.items():
    report = info["report"]
    coverage.append({
        "Crop": crop,
        "Source categories": ", ".join(report.get("classes", [])) if report else "Evaluation not available",
    })

st.header("HEALTH MODEL COVERAGE",icon=":material/health_and_safety:")
st.markdown('<p class="health-section-note">Disease and condition categories available for each crop model.</p>',unsafe_allow_html=True)
st.dataframe(
    pd.DataFrame(coverage),hide_index=True,width="stretch",
    column_config={
        "Crop":st.column_config.TextColumn("Crop",width="small"),
        "Source categories":st.column_config.TextColumn("Source categories",width="large"),
    },
)

st.space("large")
st.header("CROP DISEASE IDENTIFICATION", icon=":material/biotech:")
diagnostic_crop = st.selectbox("Crop in the image", CROPS, key="single_image_disease_crop")
diagnostic_upload = st.file_uploader(
    "Upload a crop leaf image", type=["jpg", "jpeg", "png", "webp"],
    max_upload_size=25, key="single_image_disease_upload",
)
if diagnostic_upload is not None:
    diagnostic_info = infos[diagnostic_crop]
    if not diagnostic_info["trained"]:
        st.warning(f"No saved disease classifier is available for {diagnostic_crop}.")
    else:
        diagnostic_image = Image.open(BytesIO(diagnostic_upload.getvalue())).convert("RGB")
        st.image(diagnostic_image, caption=diagnostic_upload.name, width=320)
        if not diagnostic_info["active"]:
            st.warning("This crop model is marked inactive in the coverage table. Treat its output as especially experimental.")
        if st.button("Analyze leaf image", type="primary", key="run_single_image_disease_check"):
            diagnostic_model, diagnostic_checkpoint = load_health_model(
                str(diagnostic_info["model_path"]), tuple(diagnostic_info["report"].get("classes", [])),
                diagnostic_info["model_path"].stat().st_mtime_ns,
            )
            with torch.inference_mode():
                diagnostic_tensor = IMAGE_TRANSFORM(diagnostic_image).unsqueeze(0)
                diagnostic_logits = diagnostic_model(diagnostic_tensor)
                if diagnostic_checkpoint.get("horizontal_flip_tta", False):
                    diagnostic_logits = (diagnostic_logits + diagnostic_model(torch.flip(diagnostic_tensor, dims=[3]))) / 2
                diagnostic_scores = diagnostic_logits.softmax(1)[0]
            best_index = int(diagnostic_scores.argmax())
            predicted_label = diagnostic_checkpoint["classes"][best_index]
            st.metric("Closest trained category", predicted_label)
            st.caption(f"Model score: {float(diagnostic_scores[best_index]):.1%} (not a calibrated disease probability).")
            guidance_title, guidance_text = fertilizer_guidance(diagnostic_crop, predicted_label)
            st.subheader("Fertilizer and care guidance")
            if "No fertilizer cures" in guidance_title:
                st.info(f"**{guidance_title}.** {guidance_text}")
            elif "No disease fertilizer" in guidance_title:
                st.success(f"**{guidance_title}.** {guidance_text}")
            else:
                st.warning(f"**{guidance_title}.** {guidance_text}")
            st.caption("This image model suggests a source category; it does not confirm a diagnosis. Nutrient symptoms can resemble disease, so verify with a soil/plant test or local agricultural expert before applying fertilizer.")

st.space("large")
st.header("FIELD OBSERVATION TRACKING",icon=":material/timeline:")
st.markdown('<p class="health-section-note">Compare dated views of the same field. Green-pixel measures are visual indicators, not a health grade.</p>',unsafe_allow_html=True)
selected_crop = st.selectbox("Crop being monitored", CROPS, key="health_crop")
if selected_crop == "Pulses":
    st.caption("The Pulses health classifier uses Black gram (Vigna mungo) source images; it does not cover every pulse crop.")

if selected_crop == "Sorghum":
    st.subheader("Sorghum UAV source measurements")
    st.info("The Sorghum disease specialist below distinguishes six disease labels only. It cannot recognize healthy Sorghum, and should be used only with a Sorghum leaf already suspected to show one of those diseases. The UAV nitrogen archive still has no reliable image-to-label key, so no Sorghum UAV health predictions are made.")
    specialist_report_path = ROOT / "outputs/sorghum_health_evaluation.json"
    specialist_model_path = ROOT / "models/sorghum_health_cnn.pt"
    if specialist_report_path.is_file() and specialist_model_path.is_file():
        specialist_report = json.loads(specialist_report_path.read_text(encoding="utf-8"))
        st.markdown("#### Sorghum disease-only specialist")
        st.caption("Six source categories · 7,159 unique images · image-level holdout. Not a healthy/diseased detector and not validated for UAV views.")
        sorghum_upload = st.file_uploader("Upload a Sorghum leaf image already suspected to be diseased", type=["jpg", "jpeg", "png", "webp"], max_upload_size=25, key="sorghum_disease_upload")
        if sorghum_upload is not None:
            sorghum_image = Image.open(BytesIO(sorghum_upload.getvalue())).convert("RGB")
            st.image(sorghum_image, caption=sorghum_upload.name, width=320)
            if st.button("Compare with six Sorghum disease classes", type="primary", key="run_sorghum_disease_specialist"):
                disease_model, disease_checkpoint = load_health_model(
                    str(specialist_model_path), tuple(specialist_report.get("classes", [])),
                    specialist_model_path.stat().st_mtime_ns,
                )
                with torch.inference_mode():
                    disease_tensor = IMAGE_TRANSFORM(sorghum_image).unsqueeze(0)
                    disease_scores = disease_model(disease_tensor).softmax(1)[0]
                best_class = int(disease_scores.argmax())
                st.metric("Closest source category", disease_checkpoint["classes"][best_class])
                guidance_title, guidance_text = fertilizer_guidance("Sorghum", disease_checkpoint["classes"][best_class])
                st.subheader("Fertilizer and care guidance")
                st.info(f"**{guidance_title}.** {guidance_text}")
                st.caption(f"Model score: {float(disease_scores[best_class]):.1%} (not a calibrated probability). This only compares the upload with the six trained disease categories; it does not establish that the plant is diseased.")
                st.warning("If the leaf is healthy, affected by another disease, or photographed aerially, this result may be misleading. Confirm with an agronomist or plant pathologist.")
    nitrogen_reference = ROOT / "data/sorghum_uav_nitrogen_reference.csv"
    if nitrogen_reference.is_file():
        nitrogen_data = pd.read_csv(nitrogen_reference, dtype={"season": str, "source_date": str})
        nitrogen_summary = (nitrogen_data.groupby(["season", "source_date"], sort=False)["nitrogen_percent"]
                            .agg(sample_count="count", mean_percent_n="mean", median_percent_n="median")
                            .reset_index())
        nitrogen_summary["Observation"] = nitrogen_summary["season"] + " · " + nitrogen_summary["source_date"]
        st.write("Source laboratory measurements by collection date (not a model prediction). Each bar summarizes different samples; plot IDs are unavailable, so this is not a same-plot time series.")
        st.bar_chart(nitrogen_summary.set_index("Observation")[["mean_percent_n"]])
        st.dataframe(nitrogen_summary[["season", "source_date", "sample_count", "mean_percent_n", "median_percent_n"]], hide_index=True, width="stretch")
    else:
        st.caption("Prepare the source measurements with `scripts/prepare_sorghum_nitrogen_reference.py`.")
with st.container(border=True):
    st.subheader("Compare two observation dates")
    date_cols = st.columns(2, gap="large")
    with date_cols[0]:
        st.markdown("**Observation group 1**")
        date_one = st.date_input("Capture date", value=None, key="health_group_one_date")
        uploads_one = st.file_uploader("Images from date 1 · minimum 3", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, max_upload_size=25, key="health_group_one_uploads")
    with date_cols[1]:
        st.markdown("**Observation group 2**")
        date_two = st.date_input("Capture date", value=None, key="health_group_two_date")
        uploads_two = st.file_uploader("Images from date 2 · minimum 3", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, max_upload_size=25, key="health_group_two_uploads")

    if uploads_one or uploads_two:
        if len(uploads_one) < 3 or len(uploads_two) < 3:
            st.info("Add at least three images to each observation group.")
        elif date_one is None or date_two is None:
            st.info("Choose the actual capture date once for each image group.")
        elif date_one == date_two:
            st.warning("Choose two different capture dates to compare changes over time.")
        elif st.button("Compare observation groups", type="primary", icon=":material/monitor_heart:"):
            current = infos[selected_crop]
            model, checkpoint = None, None
            if current["active"]:
                model, checkpoint = load_health_model(str(current["model_path"]), tuple(current["report"].get("classes", [])), current["model_path"].stat().st_mtime_ns)
            rows = []
            groups = (("Group 1", date_one, uploads_one), ("Group 2", date_two, uploads_two))
            with st.status("Measuring observation groups…", expanded=False):
                for group_name, observed_on, group_uploads in groups:
                    for uploaded in group_uploads:
                        image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
                        green, excess = rgb_green_metrics(image)
                        row = {"Crop": selected_crop, "Observation group": group_name, "Observed on": observed_on.isoformat(), "Image": uploaded.name, "Green-dominant pixels (%)": green, "Mean excess-green index": excess}
                        if model is not None:
                            with torch.inference_mode():
                                tensor = IMAGE_TRANSFORM(image).unsqueeze(0)
                                logits = model(tensor)
                                if checkpoint.get("horizontal_flip_tta", False):
                                    logits = (logits + model(torch.flip(tensor, dims=[3]))) / 2
                                scores = logits.softmax(1)[0]
                            best = int(scores.argmax())
                            row["Source category prediction"] = checkpoint["classes"][best]
                            row["Model score (%)"] = float(scores[best]) * 100
                        rows.append(row)

            result = pd.DataFrame(rows)
            summary = (result.groupby(["Observation group", "Observed on"], sort=False)
                       .agg(Images=("Image", "count"),
                            **{"Mean green-dominant pixels (%)": ("Green-dominant pixels (%)", "mean"),
                               "Mean excess-green index": ("Mean excess-green index", "mean")})
                       .reset_index())
            summary["Mean green-dominant pixels (%)"] = summary["Mean green-dominant pixels (%)"].round(2)
            summary["Mean excess-green index"] = summary["Mean excess-green index"].round(4)
            change = float(summary.iloc[1]["Mean green-dominant pixels (%)"] - summary.iloc[0]["Mean green-dominant pixels (%)"])
            st.subheader(f"{selected_crop} group comparison")
            metric_cols = st.columns(3)
            metric_cols[0].metric("Group 1 average", f"{summary.iloc[0]['Mean green-dominant pixels (%)']:.1f}%", f"{summary.iloc[0]['Observed on']}")
            metric_cols[1].metric("Group 2 average", f"{summary.iloc[1]['Mean green-dominant pixels (%)']:.1f}%", f"{summary.iloc[1]['Observed on']}")
            metric_cols[2].metric("Difference", f"{change:+.1f} points", help="Group 2 average minus Group 1 average. This is an image-color indicator, not a crop-health grade.")
            st.line_chart(summary.set_index("Observed on")[["Mean green-dominant pixels (%)", "Mean excess-green index"]])
            st.dataframe(summary, hide_index=True, width="stretch")
            with st.expander("View per-image measurements"):
                st.dataframe(result, hide_index=True, width="stretch")
            log = ROOT / "outputs/health_observations.csv"
            log.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(log, mode="a", header=not log.exists(), index=False)
            st.caption(f"Observation indicators saved in `{log.relative_to(ROOT).as_posix()}`; the image files are not copied into the log.")
            if model is not None:
                st.caption("Source-category outputs and scores are experimental, not calibrated probabilities, and are not validated for aerial imagery or new farms.")
            else:
                st.info(f"No active {selected_crop} health classifier is available. No health category was inferred; the RGB comparison is still available.")
            st.warning("Interpret changes only for similar views and lighting. Growth stage, shadows, weeds, harvest, and framing can change RGB indicators; verify in the field.")
