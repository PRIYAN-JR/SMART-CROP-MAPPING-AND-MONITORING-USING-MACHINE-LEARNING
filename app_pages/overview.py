import base64
from pathlib import Path
import streamlit as st
from agri_ml.supported_crops import ACTIVE_CROPS


BACKGROUND_IMAGE = Path(__file__).resolve().parents[1] / "assets" / "overview-field-background.png"
BACKGROUND_B64 = base64.b64encode(BACKGROUND_IMAGE.read_bytes()).decode("ascii")

st.markdown(f"""<style>
[data-testid="stMain"]{{min-height:100vh;background-image:linear-gradient(90deg,rgba(8,38,27,.50) 0%,rgba(10,42,30,.28) 58%,rgba(11,43,31,.17) 100%),linear-gradient(180deg,rgba(8,37,27,.16) 0%,rgba(9,40,28,.35) 100%),url('data:image/png;base64,{BACKGROUND_B64}');background-position:center 52%;background-size:cover;background-attachment:fixed}}
[data-testid="stMainBlockContainer"]{{background:transparent;padding-top:2.25rem}}
.hero{{display:flex;align-items:center;min-height:310px;position:relative;padding:clamp(1.5rem,4vw,3rem);margin:.15rem 0 1.2rem;background:transparent;border:0;box-shadow:none}}
.hero-copy{{position:relative;z-index:2;max-width:790px}}
.hero h1{{font-size:clamp(2rem,4vw,3.4rem);font-weight:800;line-height:1.12;letter-spacing:-.035em;margin:0;color:#fff;max-width:780px;text-wrap:balance;text-shadow:0 3px 22px rgba(0,0,0,.48)}}
.section-note{{color:#f2f7f2;font-size:.98rem;margin-top:-.45rem;margin-bottom:1rem;text-shadow:0 2px 10px rgba(0,0,0,.45)}}
[data-testid="stMain"] h2{{color:#fff;text-shadow:0 2px 13px rgba(0,0,0,.42)}}
.overview-summary{{margin:.4rem 0 2rem;padding:clamp(1.25rem,2.5vw,2rem);border:1px solid #e1ebe2;border-radius:22px;background:rgba(250,252,249,.97);box-shadow:0 16px 38px rgba(5,30,20,.2)}}
.summary-kicker{{margin-bottom:.55rem;color:#287451;font-size:.72rem;font-weight:800;letter-spacing:.16em}}
.overview-summary h2{{margin:0 0 .8rem;color:#17372b;font-size:1.4rem;letter-spacing:-.02em}}
.overview-summary p{{margin:.55rem 0 0;color:#43584b;font-size:.97rem;line-height:1.68}}
.crop-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;margin:1.25rem 0 2rem}}
.crop-card{{min-height:138px;box-sizing:border-box;padding:1.15rem 1.2rem;border:1px solid #dce8de;border-left:5px solid var(--accent);border-radius:17px;background:#FAFCFA;box-shadow:0 13px 30px rgba(5,30,20,.22);transition:transform .16s ease,box-shadow .16s ease}}
.crop-card:hover{{transform:translateY(-3px);box-shadow:0 17px 35px rgba(5,30,20,.25)}}
.crop-card-tag{{display:inline-block;margin-bottom:.75rem;padding:.25rem .58rem;border-radius:999px;background:var(--tint);color:var(--accent);font-size:.64rem;font-weight:800;letter-spacing:.1em}}
.crop-card h3{{margin:0;color:#183d2d;font-size:1.35rem;line-height:1.15}}
.crop-card p{{margin:.42rem 0 0;color:#64766a;font-size:.88rem}}
@media(max-width:900px){{.crop-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media(max-width:760px){{.hero{{min-height:260px;padding:1.25rem}}[data-testid="stMain"]{{background-attachment:scroll;background-position:58% center}}}}
@media(max-width:560px){{.crop-grid{{grid-template-columns:1fr}}}}
</style>
<section class="hero"><div class="hero-copy"><h1>SMART CROP MAPPING AND MONITORING USING MACHINE LEARNING</h1></div></section>""",unsafe_allow_html=True)
st.header("Crop coverage",icon=":material/yard:")
st.markdown('<p class="section-note">Crop categories currently available in the project.</p>',unsafe_allow_html=True)
crop_palette = {
    "Cotton": ("#6D4C91", "#F0EAF7"), "Maize": ("#9C6517", "#FFF1D8"),
    "Pulses": ("#287451", "#E5F3E8"), "Rice": ("#286F96", "#E4F1F8"),
    "Sugarcane": ("#3C7B53", "#E7F3E8"), "Wheat": ("#9A5D27", "#F9EBDD"),
}
crop_cards = []
for crop in ACTIVE_CROPS:
    accent, tint = crop_palette.get(crop, ("#287451", "#E5F3E8"))
    crop_detail = "<p>Bean</p>" if crop == "Pulses" else ""
    crop_cards.append(
        f'<article class="crop-card" style="--accent:{accent};--tint:{tint}">'
        f'<span class="crop-card-tag">FIELD CROP</span><h3>{crop}</h3>{crop_detail}</article>'
    )
st.markdown(f'<section class="crop-grid">{"".join(crop_cards)}</section>', unsafe_allow_html=True)

