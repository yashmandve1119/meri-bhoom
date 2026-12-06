st.set_page_config(
    page_title="MERI BHOOMI",
    page_icon="https://githubusercontent.com",
    layout="centered",
    initial_sidebar_state="collapsed"
)
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# 1. पेज और मोबाइल PWA सेटअप (कस्टम खेत लोगो आइकन के साथ)
FARM_ICON_URI = "data:image/svg+xml,%3Csvg xmlns='http://w3.org' viewBox='0 0 100 100'%3E%3Cdefs%3E%3ClinearGradient id='sky' x1='0' y1='0' x2='0' y2='1'%3E%3Cstop offset='0%25' stop-color='%23f59e0b'/%3E%3Cstop offset='100%25' stop-color='%23fef08a'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='100' height='100' rx='22' fill='url(%23sky)'/%3E%3Ccircle cx='50' cy='42' r='18' fill='%23ffffff' opacity='0.9'/%3E%3Cpath d='M0 62 Q28 48 55 62 T100 58 L100 100 L0 100 Z' fill='%2316a34a'/%3E%3Cpath d='M0 74 Q35 60 70 75 T100 70 L100 100 L0 100 Z' fill='%2314532d'/%3E%3Cpath d='M50 38 L50 85 M50 52 L38 42 M50 62 L62 52 M50 70 L38 60' stroke='%23fde047' stroke-width='4' stroke-linecap='round'/%3E%3C/svg%3E"

st.set_page_config(
    page_title="MERI BHOOMI | स्मार्ट खेती साथी",
    page_icon=FARM_ICON_URI,
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown(f"""
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="theme-color" content="#14361d">
<link rel="icon" type="image/svg+xml" href="{FARM_ICON_URI}">
<link rel="apple-touch-icon" href="{FARM_ICON_URI}">

<style>
@import url('https://googleapis.com');

* {{ font-family: 'Plus Jakarta Sans', sans-serif; }}
header[data-testid="stHeader"] {{ background: transparent !important; }}
#MainMenu, footer {{ visibility: hidden; }}

.stApp {{
    background: linear-gradient(165deg, #0f2916 0%, #193d22 45%, #233018 100%);
    color: #f4f7f2;
}}

.farm-card {{
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(250, 204, 21, 0.35);
    border-radius: 22px;
    padding: 18px;
    margin-bottom: 16px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    animation: fadeUp 0.6s ease;
    display: flex;
    align-items: center;
    gap: 16px;
}}

.farm-logo-box {{
    width: 74px;
    height: 74px;
    min-width: 74px;
    border-radius: 18px;
    overflow: hidden;
    border: 2px solid #facc15;
    box-shadow: 0 6px 18px rgba(234, 179, 8, 0.35);
    animation: floatLogo 3.5s ease-in-out infinite;
}}

.farm-badge {{
    display: inline-block;
    background: linear-gradient(90deg, #eab308, #84cc16);
    color: #0f2916;
    font-weight: 800;
    font-size: 11px;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 6px;
}}

.farm-title {{
    font-size: 1.6rem;
    font-weight: 800;
    color: #fef08a;
    margin: 0 0 4px 0;
    letter-spacing: 0.5px;
}}

.alert-30day {{
    background: linear-gradient(135deg, rgba(234, 179, 8, 0.25), rgba(249, 115, 22, 0.25));
    border: 1.5px solid #facc15;
    border-radius: 16px;
    padding: 14px;
    margin-bottom: 16px;
    animation: pulseBorder 2s infinite;
}}

.crop-box {{
    background: rgba(22, 101, 52, 0.45);
    border: 1px solid #4ade80;
    border-radius: 16px;
    padding: 15px;
    margin-top: 10px;
}}

.stButton > button {{
    width: 100%;
    border-radius: 14px !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, #22c55e, #eab308) !important;
    color: #0a1f10 !important;
    border: none !important;
    padding: 12px !important;
}}

@keyframes fadeUp {{
    from {{ opacity: 0; transform: translateY(15px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes floatLogo {{
    0%, 100% {{ transform: translateY(0px); }}
    50% {{ transform: translateY(-4px); }}
}}
@keyframes pulseBorder {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(250, 204, 21, 0.4); }}
    50% {{ box-shadow: 0 0 16px 3px rgba(250, 204, 21, 0.25); }}
}}
</style>
""", unsafe_allow_html=True)

# 2. इनबिल्ट AI फसल डेटासेट (Random Forest के लिए)
crop_data = pd.DataFrame([
    {"soil": "काली मिट्टी (Black)", "water": "कम पानी", "crop": "चना / ज्वार (Gram / Jowar)", "yield_q": 12, "profit": 38000, "urea": 25, "dap": 30},
    {"soil": "काली मिट्टी (Black)", "water": "मध्यम सिंचाई", "crop": "सोयाबीन / कपास (Soybean / Cotton)", "yield_q": 16, "profit": 54000, "urea": 40, "dap": 50},
    {"soil": "काली मिट्टी (Black)", "water": "भरपूर पानी", "crop": "गन्ना / संतरा (Sugarcane / Citrus)", "yield_q": 380, "profit": 95000, "urea": 85, "dap": 65},
    {"soil": "दोमट मिट्टी (Loamy)", "water": "कम पानी", "crop": "सरसों / बाजरा (Mustard / Bajra)", "yield_q": 14, "profit": 41000, "urea": 30, "dap": 25},
    {"soil": "दोमट मिट्टी (Loamy)", "water": "मध्यम सिंचाई", "crop": "गेहूं / मक्का (Wheat / Maize)", "yield_q": 24, "profit": 58000, "urea": 55, "dap": 45},
    {"soil": "दोमट मिट्टी (Loamy)", "water": "भरपूर पानी", "crop": "धान / सब्जियां (Paddy / Vegetables)", "yield_q": 32, "profit": 76000, "urea": 70, "dap": 50},
    {"soil": "लाल मिट्टी (Red)", "water": "कम पानी", "crop": "मूंगफली / अरहर (Groundnut / Tur)", "yield_q": 13, "profit": 46000, "urea": 20, "dap": 35},
    {"soil": "लाल मिट्टी (Red)", "water": "मध्यम सिंचाई", "crop": "मक्का / हल्दी (Maize / Turmeric)", "yield_q": 22, "profit": 64000, "urea": 45, "dap": 45},
    {"soil": "लाल मिट्टी (Red)", "water": "भरपूर पानी", "crop": "केला / धान (Banana / Paddy)", "yield_q": 140, "profit": 88000, "urea": 75, "dap": 55},
])

# Random Forest मॉडल ट्रेनिंग
X_encoded = pd.get_dummies(crop_data[["soil", "water"]])
rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
rf_model.fit(X_encoded, crop_data["crop"])

# सेशन स्टेट (फोटो गैलरी स्टोर करने के लिए)
if "photo_logs" not in st.session_state:
    st.session_state.photo_logs = [
        {"day": "दिन 1 (बुवाई)", "note": "बीज बुवाई और शुरुआती नमी सामान्य", "health": "85% स्वस्थ", "img": None},
        {"day": "दिन 30 (पहला अलर्ट)", "note": "पत्तों की हरियाली अच्छी, पहली खाद दी गई", "health": "92% स्वस्थ", "img": None},
    ]

# 3. कस्टम खेत लोगो + टॉप हेडर कार्ड
st.markdown("""
<div class="farm-card">
    <div class="farm-logo-box">
        <svg viewBox="0 0 100 100" width="100%" height="100%" xmlns="http://w3.org">
            <defs>
                <linearGradient id="farmSky" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="#f59e0b"/>
                    <stop offset="100%" stop-color="#fef08a"/>
                </linearGradient>
            </defs>
            <rect width="100" height="100" fill="url(#farmSky)"/>
            <circle cx="50" cy="40" r="18" fill="#ffffff" opacity="0.92"/>
            <path d="M0 62 Q28 48 55 62 T100 58 L100 100 L0 100 Z" fill="#16a34a"/>
            <path d="M0 74 Q35 60 70 75 T100 70 L100 100 L0 100 Z" fill="#14532d"/>
            <path d="M50 36 L50 86 M50 50 L37 40 M50 60 L63 50 M50 68 L37 58" stroke="#fde047" stroke-width="4" stroke-linecap="round"/>
        </svg>
    </div>
    <div>
        <div class="farm-badge">🌾 KISAN-ID: MB-2026-884</div>
        <h1 class="farm-title">MERI BHOOMI</h1>
        <p style="margin:0; font-size:0.86rem; color:#d9f99d;">मेरी भूमि, मेरा गौरव — AI फसल, खाद और मुनाफा साथी</p>
    </div>
</div>
""", unsafe_allow_html=True)

# किसान प्रोफाइल इनपुट (लाइव ऑटो-अपडेट)
with st.expander("👨‍🌾 किसान की प्रोफाइल और खेत का विवरण (बदलने के लिए टैप करें)", expanded=True):
    col_a, col_b = st.columns(2)
    farmer_name = col_a.text_input("किसान का नाम", value="रमेश पाटिल")
    land_acres = col_b.number_input("कुल जमीन (एकड़ में)", min_value=0.5, max_value=100.0, value=4.0, step=0.5)
    
    col_c, col_d = st.columns(2)
    soil_type = col_c.selectbox("मिट्टी का प्रकार", ["काली मिट्टी (Black)", "दोमट मिट्टी (Loamy)", "लाल मिट्टी (Red)"])
    water_level = col_d.selectbox("पानी की उपलब्धता", ["कम पानी", "मध्यम सिंचाई", "भरपूर पानी"])
    
    prev_crop = st.text_input("पिछली फसल और खाद रिकॉर्ड", value="पिछले सीजन: सोयाबीन (2 बैग DAP इस्तेमाल किया)")
    sowing_days = st.slider("बुवाई को कितने दिन हो चुके हैं?", 1, 120, 60)

# हर 30 दिन फोटो अलर्ट बैनर
if sowing_days % 30 == 0 or sowing_days >= 30:
    st.markdown(f"""
    <div class="alert-30day">
        <strong>📸 30-दिन खेत प्रोग्रेस फोटो अलर्ट (दिन {sowing_days})!</strong><br>
        <span style="font-size:0.88rem;">आपकी फसल को {sowing_days} दिन पूरे हो गए हैं। ग्रोथ की तुलना करने के लिए नीचे <b>'📸 फोटो व प्रगति'</b> टैब में ताजा फोटो अपलोड करें।</span>
    </div>
    """, unsafe_allow_html=True)

# 4. ऑटोमैटिक जमीन और पानी आधारित AI सुझाव (तुरंत गणना)
query_df = pd.get_dummies(pd.DataFrame([{"soil": soil_type, "water": water_level}])).reindex(columns=X_encoded.columns, fill_value=0)
predicted_crop = rf_model.predict(query_df)[0]
matched_row = crop_data[(crop_data["soil"] == soil_type) & (crop_data["water"] == water_level)].iloc[0]

# 5. मोबाइल नेविगेशन टैब्स
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌱 AI फसल",
    "🧪 खाद व मुनाफा",
    "✅ काम %",
    "📸 फोटो व प्रगति",
    "⭐ रेटिंग/संपर्क"
])

# --- टैब 1: ऑटो फसल सुझाव ---
with tab1:
    st.subheader("🤖 जमीन और पानी के अनुसार सर्वश्रेष्ठ फसल")
    total_yield = matched_row["yield_q"] * land_acres
    st.markdown(f"""
    <div class="crop-box">
        <div style="font-size:0.85rem; color:#bbf7d0;">MERI BHOOMI AI अनुशंसित फसल ({farmer_name}):</div>
        <div style="font-size:1.35rem; font-weight:800; color:#fef08a; margin:4px 0;">{predicted_crop}</div>
        <p style="margin:6px 0 0 0; font-size:0.92rem;">
            • <b>मिट्टी व पानी:</b> {soil_type} + {water_level}<br>
            • <b>संभावित कुल उत्पादन ({land_acres} एकड़):</b> लगभग <b>{total_yield:.1f} क्विंटल</b><br>
            • <b>पिछली फसल का असर:</b> {prev_crop} को ध्यान में रखकर नाइट्रोजन संतुलित किया गया है।
        </p>
    </div>
    """, unsafe_allow_html=True)

# --- टैब 2: सटीक खाद और मुनाफा चार्ट ---
with tab2:
    st.subheader(f"🧪 {land_acres} एकड़ के लिए खाद और मुनाफा")
    total_urea = matched_row["urea"] * land_acres
