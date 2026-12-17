"""Streamlit interface for the mobile price classification course project."""
import base64
import json
import math
from pathlib import Path
import streamlit as st

MODEL = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf8"))
TIERS = ("Low", "Medium", "High", "Very high")
URL = "https://github.com/A-Q0/mobile-price-classification"
BASE = dict(battery_power=1500,blue=1,clock_speed=2.0,dual_sim=1,fc=5,four_g=1,
            int_memory=32,m_dep=.6,mobile_wt=150,n_cores=4,pc=12,px_height=720,
            px_width=1280,ram=2048,sc_h=13,sc_w=7,talk_time=12,three_g=1,touch_screen=1,wifi=1)
EXAMPLES = {
    "Starter": dict(ram=768,battery_power=1050,px_width=854,px_height=480,int_memory=8),
    "Balanced": dict(ram=1536,battery_power=1400,int_memory=16),
    "Plus": {},
    "Max": dict(ram=3584,battery_power=1850,px_width=1920,px_height=1080,int_memory=64,n_cores=8),
}
FLAGS = dict(blue="Bluetooth",dual_sim="Dual SIM",four_g="4G",three_g="3G",touch_screen="Touchscreen",wifi="Wi-Fi")

def predict(spec):
    """Apply the notebook's feature engineering, StandardScaler and multinomial logit."""
    x = dict(spec, Screen_Area=spec['sc_h']*spec['sc_w'],
             RAM_per_Core=spec['ram']/spec['n_cores'],Camera_Total=spec['fc']+spec['pc'])
    z = [(x[k]-mu)/sigma for k,mu,sigma in zip(MODEL['columns'],MODEL['mean'],MODEL['scale'],strict=True)]
    logits = [bias+sum(a*b for a,b in zip(row,z,strict=True))
              for row,bias in zip(MODEL['coefficients'],MODEL['intercept'],strict=True)]
    weights = [math.exp(v-max(logits)) for v in logits]
    return [w/sum(weights) for w in weights]

def load_example(name):
    for key,value in (BASE | EXAMPLES[name]).items():
        st.session_state[key] = bool(value) if key in FLAGS else value

def phone(idx):
    # Layered vector wallpaper, drawn entirely offline.
    color = ['#86d4f7','#98edcf','#ffb58e','#d6bbff'][idx]
    svg=f"""<svg width="180" height="250" viewBox="0 0 180 250" xmlns="http://www.w3.org/2000/svg">
    <defs><linearGradient id="sky" x2="0.2" y2="1"><stop stop-color="#563876"/><stop offset=".56" stop-color="{color}"/><stop offset="1" stop-color="#fff1bc"/></linearGradient>
    <linearGradient id="rim"><stop stop-color="#acacbf"/><stop offset=".35" stop-color="white"/><stop offset=".8" stop-color="#707086"/><stop offset="1" stop-color="#edebeb"/></linearGradient>
    <clipPath id="glass"><rect x="40" y="19" width="100" height="212" rx="15"/></clipPath></defs>
    <g transform="rotate(11 90 125)">
    <rect x="32" y="12" width="115" height="226" rx="22" fill="#080a19" stroke="url(#rim)" stroke-width="2.4"/>
    <path d="M31 60v14m0 7v20m117-25v30" stroke="#c9bdc9" stroke-width="2.4"/>
    <g clip-path="url(#glass)"><rect width="180" height="250" fill="url(#sky)"/>
    <circle cx="104" cy="112" r="22" fill="#fff3c8"/>
    <path d="M20 119 Q42 104 80 137 T170 108V250H20" fill="#985573"/>
    <path d="M10 176 Q54 163 102 133 T170 122V250H10" fill="#5a3b66"/>
    <path d="M20 144 Q64 132 94 170 T170 158V250H20" fill="#352e56"/>
    <path d="M25 219 Q62 214 90 185 T170 161V250H25" fill="#1d213e"/>
    <path d="M72 225h37" stroke="white" stroke-width="2.5" stroke-linecap="round"/>
    </g><rect x="75" y="24" width="30" height="8" rx="4" fill="#09091a"/></g></svg>"""
    return base64.b64encode(svg.encode()).decode()

def result(probs):
    best = probs.index(max(probs))
    rows = ""
    for i,(tier,p) in enumerate(zip(TIERS,probs)):
        pct = "&lt;0.1%" if p < .0005 else ("&gt;99.9%" if p>.9995 else f"{p:.1%}")
        rows += f'<div class="barrow"><span>{tier}</span><div class="track"><div style="width:{100*p}%;background:{"#ffb58e" if i==best else "#8785b3"}"></div></div><b>{pct}</b></div>'
    st.html(f"""<div class="result"><div class="hero">
      <div class="prediction"><div class="eyebrow">Predicted price range</div><div class="tier">{TIERS[best]}</div>
      <div class="pill">Class {best}</div></div>
      <img alt="" src="data:image/svg+xml;base64,{phone(best)}"></div>
      <div class="prob"><div class="eyebrow">Model probabilities</div>{rows}</div>
      <div class="foot">These are relative categories in the training data. The model does not estimate retail prices.</div></div>""")

CSS = """<style>
.stApp {background:#f6f5f2;color:#202136}
[data-testid=stHeader]{background:transparent}
.block-container {max-width:1120px;padding:3.3rem 2rem 2rem}
.stApp [data-testid=stWidgetLabel] p,.stApp [data-testid=stExpander] summary {color:#292941!important}
.st-key-inputs {background:white;border:1px solid #e3e2e5!important;border-radius:22px!important;padding:24px!important}
.st-key-inputs button {border-radius:10px!important;background:#faf9f7;color:#252442;border:1px solid #dddde4}
.st-key-inputs button:hover {background:#ffe7dc;border-color:#b34732;color:#79271b}
.st-key-inputs [data-testid=stNumberInputContainer],.st-key-inputs input {background:#f1f2f6;color:#141533}
.mast {display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #dad8da;padding-bottom:16px}
.mast a {text-decoration:none;color:#41415b;font-size:14px;font-weight:600}
.brand {font-size:16px;letter-spacing:-.3px;font-weight:750;display:flex;align-items:center;gap:10px}
.mark {display:flex;align-items:end;gap:3px;background:#23223e;padding:8px;border-radius:9px;height:32px}
.mark i{display:block;background:#ffb58e;width:4px;border-radius:4px}
.main-title {font-size:clamp(30px,4.4vw,46px);line-height:1.13;font-weight:750;letter-spacing:-1.8px;margin:12px 0 8px}
.sub {font-size:16px;color:#606075;margin:0 0 12px;line-height:1.55}
.sec {display:flex;justify-content:space-between;align-items:center;font-size:20px;font-weight:700;letter-spacing:-.5px}
.tiny{font-size:13px;color:#66647c;letter-spacing:0;font-weight:400}
.result {background:#1e1d39;color:white;border-radius:22px;overflow:hidden}
.hero {position:relative;display:flex;align-items:center;min-height:218px;background:radial-gradient(ellipse at 88% 85%,#a85e72 0%,#4e365b 30%,transparent 66%),#252340;overflow:hidden}
.hero img{position:absolute;right:2%;top:2px;width:39%;height:214px;filter:drop-shadow(7px 10px 8px #12112a80)}
.prediction {padding:28px;z-index:1}
.eyebrow {color:#cfcfe2;text-transform:uppercase;font-size:11px;font-weight:700;letter-spacing:1.5px}
.tier{font-weight:700;letter-spacing:-2px;font-size:clamp(36px,4vw,54px);line-height:1.25;margin:8px 0 12px}
.pill{display:inline-block;background:#ffb58e;color:#341d27;padding:4px 11px;border-radius:8px;font-size:13px;font-weight:650}
.prob {padding:24px 28px 15px}
.barrow {display:grid;grid-template-columns:74px 1fr 67px;align-items:center;font-size:14px;margin:17px 0;gap:10px}
.barrow b {text-align:right;font-variant-numeric:tabular-nums;font-weight:550}
.track {background:#383954;height:8px;border-radius:8px;overflow:hidden}
.track div {height:100%;border-radius:8px}
.foot {border-top:1px solid #3b3b56;color:#c6c5da;font-size:13px;line-height:1.55;margin:0 28px;padding:17px 0 22px}
.stApp [data-testid=stExpander]{background:white;border-radius:12px}
[data-testid=stSliderThumbValue]{color:#a83e29!important}
.quick {display:none}
.st-key-inputs button p,.stApp [data-testid=stExpander] p,.stApp [data-testid=stExpander] li{color:#292941}
.stApp [data-testid=stNumberInputContainer] button{color:#202136;background:#efeff5}
.stApp [data-testid=stNumberInputContainer] input{-webkit-text-fill-color:#202136}
@media(max-width:750px){.quick{display:flex;justify-content:space-between;align-items:center;padding:10px 15px;background:#24233e;color:white;border-radius:12px;font-size:14px}.quick b{color:#ffb58e}.block-container{padding:3rem 1rem 1rem}.st-key-inputs{padding:16px!important}.prediction,.prob{padding:20px}.tier{font-size:35px}.eyebrow{font-size:10px;letter-spacing:1px}.hero img{width:34%}.hero{min-height:192px}.hero img{height:186px}.st-key-inputs [data-testid=stHorizontalBlock]{flex-wrap:wrap}.st-key-inputs [data-testid=stColumn]{min-width:42%!important;flex:1 1 42%!important}}
</style>"""

def main():
    st.set_page_config(page_title="Phone Price Classifier",page_icon="📱",layout="wide")
    st.html(CSS)
    st.html(f"""<div class="mast"><div class="brand"><span class="mark"><i style="height:6px"></i><i style="height:11px"></i><i style="height:16px"></i></span> Mobile ML</div><a href="{URL}" target="_blank" rel="noopener">View on GitHub ↗</a></div>
    <div class="main-title">Phone price classifier</div><div class="sub">Choose an example or change the specs to see how the predicted price range shifts.</div>""")
    if 'ram' not in st.session_state:
        load_example('Plus')
    quick = st.empty()
    left,right = st.columns([1.1,1],gap="medium")
    with left, st.container(key="inputs",border=True):
        st.html('<div class="sec">Phone specs <span class="tiny">Load an example</span></div>')
        for col,name in zip(st.columns(4,gap='small'),EXAMPLES):
            col.button(name,on_click=load_example,args=(name,),width='stretch')
        for key,label,unit in [('ram','RAM','MB'),('battery_power','Battery capacity','mAh'),('px_width','Pixel width','px'),('px_height','Pixel height','px')]:
            lo,hi = map(int,MODEL["bounds"][key])
            st.slider(label,max(1,lo),hi,key=key,format='%d '+unit)
        with st.expander("More specifications · 16 inputs"):
            numeric=[('int_memory','Storage (GB)'),('n_cores','CPU cores'),('clock_speed','Clock speed (GHz)'),
                     ('mobile_wt','Weight (g)'),('m_dep','Depth (cm)'),('talk_time','Talk time (h)'),
                     ('sc_h','Screen height (cm)'),('sc_w','Screen width (cm)'),('pc','Rear camera (MP)'),('fc','Front camera (MP)')]
            cols = st.columns(2)
            for i,(k,label) in enumerate(numeric):
                kind=type(BASE[k])
                low,high=map(kind,MODEL['bounds'][k])
                if k=='sc_w': low=1
                cols[i%2].number_input(label,low,high,step=.1 if kind==float else 1,key=k)
            flags=st.columns(2)
            for i,(k,label) in enumerate(FLAGS.items()):
                flags[i%2].checkbox(label,key=k)
    spec={k:st.session_state[k] for k in BASE}
    probs = predict(spec)
    quick.html(f'<div class="quick">Predicted range <b>{TIERS[probs.index(max(probs))]}</b></div>')
    with right:
        result(probs)
    with st.expander("How the model works"):
        m=MODEL['metrics']
        st.markdown(f"""**Logistic regression** uses 20 phone specifications and three calculated features (screen area, RAM per core and combined camera megapixels). The notebook compares three models using five-fold cross-validation.

**Evaluation** reached {m['accuracy']:.1%} accuracy ({m['correct']} of {m['holdout']} held-out phones) and {m['macro_f1']:.3f} macro F1. The app uses the model refitted on all 2,000 labeled phones. Its probabilities are estimates, not a measure of real-world accuracy.

**Limits** — Slider ranges follow the [Kaggle dataset](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification) and exclude zero screen dimensions. Width and height use the dataset’s landscape orientation. Modern phones often exceed these ranges. Examples are illustrative combinations.

[Project notebook]({URL}/blob/main/mobile_price_classification.ipynb) · [Presentation]({URL}/blob/main/presentation.pdf)""")
    st.html('<div class="tiny">Abdullah Salem Bin Aqeel &amp; Anas Al-Sulimani · King Abdulaziz University · COCS 443</div>')

if __name__=="__main__":
    main()
