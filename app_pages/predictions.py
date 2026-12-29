from io import BytesIO
from pathlib import Path
import json
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from agri_ml.model import CropCNNLSTM
from agri_ml.supported_crops import ACTIVE_REVIEW_CROPS, ACTIVE_UAV_CROPS

ROOT=Path(__file__).resolve().parents[1]
DEMO_MODEL=ROOT/"models"/"kaggle_crop_demo_cnn_lstm.pt"
DEMO_REPORT=ROOT/"outputs"/"kaggle_crop_demo_evaluation.json"
UAV_MODEL=ROOT/"models"/"uav_activefivecrop_cnn_lstm.pt"
UAV_REPORT=ROOT/"outputs"/"uav_activefivecrop_evaluation.json"
if not UAV_MODEL.is_file():
    UAV_MODEL=ROOT/"models"/"uav_eightcrop_cnn_lstm.pt"
    UAV_REPORT=ROOT/"outputs"/"uav_eightcrop_evaluation.json"
    if not UAV_MODEL.is_file():
        UAV_MODEL=ROOT/"models"/"uav_fivecrop_cnn_lstm.pt"
        UAV_REPORT=ROOT/"outputs"/"uav_fivecrop_evaluation.json"
        if not UAV_MODEL.is_file():
            UAV_MODEL=ROOT/"models"/"uav_rice_pulses_soybean_cnn_lstm.pt"
            UAV_REPORT=ROOT/"outputs"/"uav_rice_pulses_soybean_evaluation.json"
MEAN=(0.485,0.456,0.406); STD=(0.229,0.224,0.225)

@st.cache_resource
def load_model(path):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    model=CropCNNLSTM(len(checkpoint["classes"]),pretrained=False)
    model.load_state_dict(checkpoint["state_dict"]); model.eval()
    # The seven-crop review checkpoint predates this metadata and was trained at 224 px.
    input_size=int(checkpoint.get("input_size",224))
    return model,checkpoint["classes"],input_size

def predict(model,classes,image,input_size,active_classes):
    # Keep inference preprocessing identical to the model's training transform.
    preprocess=transforms.Compose([transforms.Resize(input_size),transforms.CenterCrop(input_size),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    tensor=preprocess(image).unsqueeze(0).unsqueeze(0)
    with torch.no_grad(): logits=model(tensor,torch.ones(1,dtype=torch.long))[0]
    active_indices=[index for index,label in enumerate(classes) if label in active_classes]
    if not active_indices:
        raise ValueError("This checkpoint has no active crop labels.")
    probs=logits[active_indices].softmax(0)
    ranked=[(classes[index],float(probs[position])) for position,index in enumerate(active_indices)]
    return sorted(ranked,key=lambda x:x[1],reverse=True)

def render_model_result(image_file, image, model_path, title, scope, active_classes, mode, report_path):
    with st.container(border=True):
        st.subheader(title)
        if not model_path.is_file():
            st.error(f"This model is unavailable: {model_path.name}")
            return None
        try:
            model, classes, input_size = load_model(str(model_path))
            ranked = predict(model, classes, image, input_size, active_classes)
            st.markdown("**Identified crop**")
            st.subheader(ranked[0][0])
            st.caption(f"{ranked[0][1]:.1%} model confidence")
            if report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if set(report.get("classes", [])) == set(active_classes):
                    st.caption(f"Saved held-out score: {report.get('test_accuracy', 0):.1%}; this is not a guarantee for this image.")
            return ranked
        except Exception as exc:
            st.error(f"Could not classify with this model: {exc}")
            return None

st.markdown("""<style>
.analysis-hero{display:grid;grid-template-columns:minmax(0,1fr) 270px;align-items:center;gap:1rem;overflow:hidden;padding:1.35rem 1.8rem;margin:.25rem 0 1.35rem;border:1px solid #d9e9df;border-radius:24px;background:radial-gradient(ellipse at 92% 10%,rgba(125,186,148,.2),transparent 38%),linear-gradient(120deg,#eff8f7,#e9f4ec);box-shadow:0 14px 34px rgba(28,76,54,.08)}
.analysis-hero h1{font-size:clamp(1.7rem,3vw,2.5rem);line-height:1.14;letter-spacing:-.035em;color:#123d2e;margin:0;font-weight:780}
.analysis-kicker{font-size:.7rem;letter-spacing:.16em;font-weight:750;color:#37805b;text-transform:uppercase;margin-bottom:.55rem}
.analysis-art{width:100%;height:150px;display:block}
.profile-title{color:#173e2f;font-size:1.05rem;font-weight:720;margin-bottom:.25rem}
@media(max-width:720px){.analysis-hero{grid-template-columns:1fr;padding:1.35rem}.analysis-art{height:110px;max-width:340px;margin:0 auto}}
</style>
<section class="analysis-hero"><div><div class="analysis-kicker">Field intelligence · image classification</div><h1>CROP IMAGE ANALYSIS</h1></div><svg class="analysis-art" viewBox="0 0 320 170" role="img" aria-label="Illustration of a drone surveying crop rows"><defs><linearGradient id="plot" x2="0" y2="1"><stop stop-color="#9cca83"/><stop offset="1" stop-color="#367c55"/></linearGradient></defs><rect x="12" y="20" width="296" height="135" rx="22" fill="#d9ece0"/><path d="M32 101 Q160 72 288 101 V145 H32Z" fill="url(#plot)"/><path d="M45 113 Q160 88 275 113 M42 128 Q160 101 278 128 M43 142 Q160 115 277 142" fill="none" stroke="#e4d68d" stroke-width="5" opacity=".86"/><path d="M126 61h68m-51-9h34m-17 0v9m-34-12-13-7m13 7 13-7m34 7 13-7m-13 7-13-7" stroke="#174d39" stroke-width="4" stroke-linecap="round" fill="none"/><circle cx="126" cy="61" r="5" fill="#2b7951"/><circle cx="194" cy="61" r="5" fill="#2b7951"/><path d="M160 68 144 99h32Z" fill="#8cc777" opacity=".58"/></svg></section>""",unsafe_allow_html=True)
uav_tab, photo_tab = st.tabs(["Overhead UAV", "Regular field photo"])

with uav_tab:
    with st.container(horizontal=True):
        for label in ACTIVE_UAV_CROPS:
            st.badge(label, color="green")
    uav_upload = st.file_uploader("Upload a UAV crop image", type=["jpg", "jpeg", "png", "webp"], max_upload_size=25, key="uav_crop_upload")
    if uav_upload is not None:
        try:
            uav_image = Image.open(BytesIO(uav_upload.getvalue())).convert("RGB")
            st.image(uav_image, caption=uav_upload.name, width="stretch")
            render_model_result(
                uav_upload, uav_image, UAV_MODEL, "Verified-UAV CNN–LSTM",
                "For overhead UAV imagery.", ACTIVE_UAV_CROPS, "verified_uav", UAV_REPORT,
            )
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")

with photo_tab:
    st.caption("Use this model for ground-level photos of crop plants or fields.")
    with st.container(horizontal=True):
        for label in ACTIVE_REVIEW_CROPS:
            st.badge(label, color="green")
    photo_upload = st.file_uploader("Upload a regular field photo", type=["jpg", "jpeg", "png", "webp"], max_upload_size=25, key="regular_crop_upload")
    if photo_upload is not None:
        try:
            photo_image = Image.open(BytesIO(photo_upload.getvalue())).convert("RGB")
            st.image(photo_image, caption=photo_upload.name, width="stretch")
            render_model_result(
                photo_upload, photo_image, DEMO_MODEL, "Regular-photo CNN–LSTM",
                "For regular field photos.", ACTIVE_REVIEW_CROPS, "review_demo", DEMO_REPORT,
            )
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")
