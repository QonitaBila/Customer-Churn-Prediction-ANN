import base64
import hashlib
import hmac
import html
import json
import re
import secrets
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="ChurnSense AI", page_icon="📊", layout="wide",
                   initial_sidebar_state="collapsed")

BASE = Path(__file__).resolve().parent
TUNED = 0.65
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BIN_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
MULTI_COLS = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
              "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
              "Contract", "PaymentMethod"]
C = dict(indigo="#5B54F5", peri="#7C7CFF", sky="#62B0F5", mint="#5CE8B5",
         red="#FF5C7A", amber="#FFC857", text="#E8ECFF", mute="#A3AED9")

# ---------- Ikon sidebar (SVG) ----------
ICONS = ["<path d='M3 11l9-8 9 8'/><path d='M5 10v10h14V10'/>",
         "<path d='m12 14 4-4'/><path d='M3.34 19a10 10 0 1 1 17.32 0'/>",
         "<path d='M6 3h9l4 4v14H6z'/><path d='M9 17v-3M12 17v-6M15 17v-4'/>",
         "<path d='M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z'/><path d='M8.5 12l2.5 2.5 4.5-5'/>",
         "<path d='M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z'/><path d='M8.5 12h.01M12 12h.01M15.5 12h.01'/>",
         "<rect x='3.5' y='3.5' width='17' height='17' rx='2'/><path d='M6.5 12h3l1.5-3 2 6 1.5-3h3'/>"]
ICON_BOTTOM = {"set": "<circle cx='12' cy='12' r='3'/><circle cx='12' cy='12' r='8' stroke-dasharray='3 2.2'/>",
               "out": "<path d='M10 4H5v16h5'/><path d='M9 12h11M16 8l4 4-4 4'/>"}


def icon(path, color):
    return ('url("data:image/svg+xml;utf8,<svg xmlns=\'http://www.w3.org/2000/svg\' viewBox=\'0 0 24 24\' '
            'fill=\'none\' stroke=\'%s\' stroke-width=\'1.7\' stroke-linecap=\'round\' '
            'stroke-linejoin=\'round\'>%s</svg>")' % (color, path))


PAGES = ["Dashboard", "Prediksi", "Analisis Model", "Pipeline Data", "Saran Retensi", "Threshold"]
st.session_state.setdefault("page", "Dashboard")
st.session_state.setdefault("q", "")
st.session_state.setdefault("pname", "Qonita Nashifa")
st.session_state.setdefault("prole", "Customer Analytics")
st.session_state.setdefault("threshold", TUNED)
for _k in ("pname", "prole", "threshold"):  # jaga nilai widget saat pindah halaman
    st.session_state[_k] = st.session_state[_k]
page = st.session_state.page
THRESHOLD = st.session_state.threshold
THR_TXT = f"{THRESHOLD:.2f}".replace(".", ",")


def goto(pg):
    st.session_state.update(page=pg, q="")


def logout():
    st.session_state.update(auth=False, page="Dashboard", q="")


MUTE = "%238FA3C9"
NAV_CSS = ""
for i, p in enumerate(ICONS):
    if PAGES[i] == page:
        bg = icon(p, "white") + " center/26px no-repeat, linear-gradient(135deg,#5B54F5,#62B0F5)"
        extra = "box-shadow:0 0 34px rgba(98,176,245,.75)!important;"
    else:
        bg = icon(p, MUTE) + " center/26px no-repeat, rgba(0,0,0,0)"
        extra = ""
    NAV_CSS += f".st-key-nav_{i} button{{background:{bg}!important;{extra}}}"
for k, p in ICON_BOTTOM.items():
    if k == "set" and page == "Pengaturan":
        NAV_CSS += (f".st-key-nav_{k} button{{background:{icon(p, 'white')} center/26px no-repeat, "
                    "linear-gradient(135deg,#5B54F5,#62B0F5)!important;box-shadow:0 0 34px rgba(98,176,245,.75)!important;}")
    else:
        NAV_CSS += f".st-key-nav_{k} button{{background:{icon(p, MUTE)} center/26px no-repeat, rgba(0,0,0,0)!important;}}"

LABELS = {**{str(i): n for i, n in enumerate(PAGES)}, "set": "Pengaturan", "out": "Keluar"}
for k, n in LABELS.items():
    NAV_CSS += (f".st-key-nav_{k}{{position:relative;}}"
                f".st-key-nav_{k}:hover::after{{content:'{n}';position:absolute;left:calc(100% + 8px);top:50%;"
                "transform:translateY(-50%);background:#0B1A4A;border:1px solid rgba(255,255,255,.18);color:#E8ECFF;"
                "padding:6px 12px;border-radius:8px;font-size:13px;white-space:nowrap;z-index:99;pointer-events:none;}")
NAV_CSS += '[data-testid="stTooltipContent"]{display:none!important;}'

_logo = BASE / "logo.png"
LOGO = base64.b64encode(_logo.read_bytes()).decode() if _logo.exists() else ""
BELL = icon("<path d='M6 16V11a6 6 0 0 1 12 0v5l1.5 2h-15z'/><path d='M10 21h4'/>", "%23E8ECFF")
SRCH = icon("<circle cx='11' cy='11' r='7'/><path d='M20 20l-3.5-3.5'/>", "%238FA3C9")
PROF_BG = (f"url(data:image/png;base64,{LOGO}) center/82% no-repeat,#EAF7F6" if LOGO
           else "linear-gradient(135deg,#5B54F5,#5CE8B5)")
NAV_CSS += """
.st-key-hdr [data-testid="stHorizontalBlock"]{align-items:flex-start!important;}
.st-key-hdr [data-testid="stColumn"],.st-key-hdr [data-testid="column"]{height:48px;}
.st-key-hdr .logo{height:48px;display:flex;align-items:center;font-size:36px;}
.st-key-hdr .chip{display:inline-flex;align-items:center;height:48px;padding:0 20px;font-size:17px;}
.st-key-hdr .utxt{height:48px;display:flex;flex-direction:column;justify-content:center;align-items:flex-end;white-space:nowrap;text-align:right;
 line-height:1.25;font-size:17px;font-weight:600;}
.st-key-hdr .utxt{min-width:0;}
.st-key-hdr .utxt b,.st-key-hdr .utxt span{display:block;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.st-key-hdr .utxt b{font-weight:600;}
.st-key-hdr .utxt span{font-size:13px;font-weight:400;color:#A3AED9;}
.st-key-hdr [data-testid="stTextInputRootElement"],.st-key-hdr [data-baseweb="base-input"],
.st-key-hdr [data-baseweb="input"]{background:transparent!important;border:0!important;box-shadow:none!important;}
.st-key-hdr [data-testid="stTextInput"] input{height:48px;border-radius:12px;
 border:1px solid rgba(255,255,255,.28)!important;background-color:rgba(255,255,255,.09)!important;
 background-image:@@SRCH@@;background-repeat:no-repeat;background-position:14px center;background-size:20px;
 padding-left:46px!important;font-size:17px;color:#E8ECFF;}
.st-key-hdr [data-testid="stTextInput"] input::placeholder{color:#A3AED9;opacity:1;}
.st-key-hdr .st-key-bell button,.st-key-hdr .st-key-prof button{position:relative;width:48px!important;
 height:48px;min-height:0;padding:0!important;border-radius:12px!important;border:1px solid rgba(255,255,255,.28)!important;}
.st-key-hdr .st-key-bell button{background:@@BELL@@ center/24px no-repeat,rgba(255,255,255,.09)!important;}
.st-key-hdr .st-key-bell button::after{content:"";position:absolute;top:10px;right:12px;width:9px;height:9px;
 border-radius:50%;background:#5CE8B5;box-shadow:0 0 8px #5CE8B5;}
.st-key-hdr .st-key-prof button{border-radius:50%!important;background:@@PROFBG@@!important;}
.st-key-hdr .st-key-bell button *,.st-key-hdr .st-key-prof button *{display:none!important;}
.st-key-hdr .st-key-mdl [data-testid="stPopover"]{display:flex;justify-content:flex-end;}
.st-key-hdr .st-key-mdl button{height:48px;min-height:0;padding:0 20px!important;white-space:nowrap;}
.st-key-hdr .st-key-mdl button p{font-size:17px;}
""".replace("@@SRCH@@", SRCH).replace("@@BELL@@", BELL).replace("@@PROFBG@@", PROF_BG)

# ---------- CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="css"] {font-family:'Plus Jakarta Sans',sans-serif;}
.stApp{background:
 radial-gradient(900px 520px at 6% 8%,rgba(30,90,220,.50),transparent 60%),
 radial-gradient(800px 600px at 96% 94%,rgba(91,84,245,.28),transparent 60%),linear-gradient(160deg,#0B2260 0%,#071540 45%,#050B1F 100%);color:#E8ECFF;}
header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],footer,#MainMenu{display:none!important;}
[data-testid="stStatusWidget"]{background:#0B1A4A;color:#E8ECFF;border-radius:10px;}
.block-container{max-width:1700px;padding:1.2rem 2rem 2rem 130px;}
h1,h2,h3,p,label{color:#E8ECFF;}

/* Sidebar ikon melayang */
.st-key-nav{position:fixed;left:max(24px,calc((100vw - 1700px)/2 + 24px));top:96px;width:84px;
 height:calc(100vh - 122px);background:linear-gradient(180deg,rgba(255,255,255,.15),rgba(255,255,255,.06));
 border:1px solid rgba(255,255,255,.24);border-radius:22px;backdrop-filter:blur(14px);
 padding:22px 0;align-items:center;z-index:50;}
.st-key-nav{gap:16px!important;}
.st-key-nav .stButton{display:flex;justify-content:center;}
.st-key-nav .stButton>button{width:52px;height:52px;min-height:0;padding:0;border-radius:16px;
 border:0;color:transparent;box-shadow:none;}
.st-key-nav_set{margin-top:auto;}
.st-key-nav .stButton>button p{display:none;}

/* Header */
.st-key-hdr{margin-left:-106px;width:calc(100% + 106px);margin-bottom:10px;}
.logo{font-size:32px;font-weight:600;} .logo i{font-style:normal;
 background:linear-gradient(90deg,#7C7CFF,#5CE8B5);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.search{width:400px;padding:11px 16px;border-radius:12px;color:#A3AED9;
 border:1px solid rgba(255,255,255,.24);background:rgba(255,255,255,.09);}
.chip{margin-left:auto;padding:11px 18px;border-radius:12px;border:1px solid rgba(255,255,255,.24);
 background:rgba(255,255,255,.09);}
.bell{width:46px;height:46px;border-radius:12px;border:1px solid rgba(255,255,255,.24);
 background:rgba(255,255,255,.09);display:grid;place-items:center;}
.user{display:flex;gap:12px;align-items:center;text-align:right;font-size:14px;line-height:1.3;}
.user small{color:#A3AED9;}
.av{width:46px;height:46px;border-radius:50%;background:#EAF7F6;padding:3px;object-fit:contain;border:2px solid rgba(255,255,255,.4);display:grid;place-items:center;font-weight:700;color:#06122E;}
.ttl{font-size:34px;font-weight:500;margin:6px 0 18px;}
.sub{font-size:22px;font-weight:500;margin-bottom:6px;}

/* Kartu */
[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(160deg,rgba(255,255,255,.15),rgba(255,255,255,.05) 55%,rgba(255,255,255,.09));
 border:1px solid rgba(255,255,255,.24)!important;border-radius:12px;backdrop-filter:blur(16px);box-shadow:inset 0 1px 0 rgba(255,255,255,.22),0 10px 30px rgba(0,0,0,.28);}
.kpi{background:linear-gradient(160deg,rgba(255,255,255,.15),rgba(255,255,255,.05) 55%,rgba(255,255,255,.09));
 border:1px solid rgba(255,255,255,.26);border-radius:12px;padding:18px 26px;box-shadow:inset 0 1px 0 rgba(255,255,255,.22),0 10px 30px rgba(0,0,0,.28);}
.kpi b{display:block;font-size:54px;font-weight:400;line-height:1.15;
 background:linear-gradient(90deg,#7C7CFF,#62B0F5,#5CE8B5);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.kpi span{font-size:22px;}
.rt{display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-top:1px solid rgba(255,255,255,.08);}
.rt span{font-size:18px;color:#A3AED9;} .rt b{font-size:34px;font-weight:400;}
.res{font-size:26px;font-weight:700;text-align:center;margin:-8px 0 6px;}
.tbl{width:100%;border-collapse:collapse;} .tbl th{color:#A3AED9;font-weight:500;text-align:left;padding:8px;}
.tbl td{padding:8px;border-top:1px solid rgba(255,255,255,.08);}
.modebar-container{display:none!important;}
.st-key-hdr [data-testid="stPopover"] button{background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.24);
 border-radius:12px;color:#E8ECFF;}
.stButton>button{width:100%;border:0;border-radius:12px;padding:.7rem;font-weight:600;color:#fff;
 background:linear-gradient(90deg,#5B54F5,#62B0F5);box-shadow:0 0 24px rgba(98,176,245,.35);}
.stButton>button:hover{filter:brightness(1.12);color:#fff;}
[data-testid="stCode"],[data-testid="stCode"] pre{background:rgba(255,255,255,.09)!important;}
[data-testid="stCode"] code,[data-testid="stCode"] span{color:#E8ECFF!important;}
""" + NAV_CSS + "</style>", unsafe_allow_html=True)


# ---------- Model ----------
def _strip_quant(o):
    """Hapus argumen quantization_config (ada di Keras baru, tidak dikenal Keras lama)."""
    if isinstance(o, dict):
        return {k: _strip_quant(v) for k, v in o.items() if k != "quantization_config"}
    if isinstance(o, list):
        return [_strip_quant(v) for v in o]
    return o


def _load_model_files():
    import json
    import tempfile
    import zipfile
    from tensorflow import keras

    src = BASE / "model_churn.keras"
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "model_compat.keras"
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "config.json":
                    data = json.dumps(_strip_quant(json.loads(data))).encode("utf-8")
                zout.writestr(item, data)
        model = keras.models.load_model(str(dst), compile=False)
    return model, joblib.load(BASE / "scaler.pkl"), joblib.load(BASE / "kolom.pkl")


@st.cache_resource
def _preload():
    """Mulai memuat model di thread latar belakang (sekali per server) agar halaman login langsung tampil."""
    box = {}

    def work():
        try:
            box["res"] = _load_model_files()
        except Exception as e:
            box["err"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    box["thread"] = t
    return box


_box = _preload()


def encode(d):
    row = pd.DataFrame(0.0, index=[0], columns=cols)
    row["gender"] = 1 if d["gender"] == "Male" else 0
    row["SeniorCitizen"] = d["SeniorCitizen"]
    for c in BIN_COLS:
        row[c] = 1 if d[c] == "Yes" else 0
    for c in NUM_COLS:
        row[c] = d[c]
    for c in MULTI_COLS:
        k = f"{c}_{d[c]}"
        if k in row.columns:
            row[k] = 1
    row[NUM_COLS] = scaler.transform(row[NUM_COLS])
    return row


def tier(p):
    if p < 0.30: return "Rendah", C["mint"], "Pelanggan stabil. Pertahankan layanan dan beri apresiasi berkala."
    if p < THRESHOLD: return "Sedang", C["sky"], "Pantau pelanggan ini. Tawarkan paket tambahan atau survei kepuasan."
    if p < 0.85: return "Tinggi", C["amber"], "Risiko churn tinggi. Hubungi dengan penawaran retensi dan kontrak jangka panjang."
    return "Kritis", C["red"], "Risiko sangat tinggi. Prioritaskan kontak langsung oleh tim retensi."


def style(fig, h=300):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=C["mute"], family="Plus Jakarta Sans"),
                      legend=dict(font=dict(color=C["text"], size=14), orientation="h", y=1.12))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    return fig


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><b>{value}</b><span>{label}</span></div>', unsafe_allow_html=True)


def face(color, mouth):
    return (f"<svg width='64' height='64' viewBox='0 0 64 64'><circle cx='32' cy='32' r='30' fill='{color}'/>"
            "<circle cx='22' cy='25' r='3.5' fill='#06122E'/><circle cx='42' cy='25' r='3.5' fill='#06122E'/>"
            f"<path d='{mouth}' stroke='#06122E' stroke-width='3.5' fill='none' stroke-linecap='round'/></svg>")


t = np.round(np.arange(0.10, 0.95, 0.05), 2)
series = {
    "Precision": ([.3471, .3728, .4015, .4307, .4520, .4646, .4806, .5078, .5175, .5309, .5429, .5627, .5732, .6175, .6682, .7395, .7250], C["sky"]),
    "Recall": ([.9893, .9679, .9536, .9429, .9071, .8679, .8393, .8179, .7929, .7679, .7464, .7214, .6714, .6286, .5036, .3143, .1036], C["mint"]),
    "F1-Score": ([.5139, .5382, .5651, .5913, .6033, .6052, .6112, .6265, .6262, .6277, .6286, .6322, .6184, .6230, .5743, .4411, .1812], C["peri"])}
ACC = [.5038, .5597, .6108, .6544, .6837, .6998, .7169, .7415, .7491, .7585, .7661, .7775, .7803, .7983, .8021, .7888, .7519]

# ---------- Login ----------
USERS = {"admin": {"hash": "2b63348af214eedd6ca0ab82da3e9da92a1b4af12b9467e7d4e624fd446776c2", "name": "Qonita Nashifa", "role": "Customer Analytics"}}


def _hash(pw):
    return hashlib.sha256(("churnsense:" + pw).encode()).hexdigest()


USERS_FILE = BASE / "users.json"


def _load_users():
    try:
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _pbkdf2(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()


def _check(uname, pw):
    acc = USERS.get(uname)
    if acc and hmac.compare_digest(_hash(pw), acc["hash"]):
        return acc
    acc = _load_users().get(uname)
    if acc and hmac.compare_digest(_pbkdf2(pw, acc["salt"]), acc["hash"]):
        return acc
    return None


def _register(name, uname, pw):
    users = _load_users()
    if uname in USERS or uname in users:
        return "Username sudah dipakai, coba yang lain."
    salt = secrets.token_hex(16)
    users[uname] = {"name": name.strip() or uname, "role": "Pengguna", "salt": salt, "hash": _pbkdf2(pw, salt)}
    try:
        USERS_FILE.write_text(json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        return f"Gagal menyimpan akun: {e}"
    return None


def _enter(uname, acc):
    st.session_state.update(auth=True, user=uname, pname=acc["name"], prole=acc["role"], page="Dashboard")
    st.rerun()


if not st.session_state.get("auth"):
    def _dc(inner, size="5.5vw", rot=0, dur=7, delay=0, **pos):
        p = "".join(f"{k}:{v};" for k, v in pos.items())
        return (f'<div class="dc" style="{p}width:clamp(48px,{size},120px);height:clamp(48px,{size},120px);'
                f'--r:{rot}deg;animation-duration:{dur}s;animation-delay:-{delay}s">{inner}</div>')

    def _bub(color):
        return ('<div style="width:100%;height:100%;border-radius:50%;opacity:.55;background:radial-gradient('
                f'circle at 30% 30%,rgba(255,255,255,.7),{color} 62%)"></div>')

    bars = ("<svg viewBox='0 0 80 60'><rect x='6' y='34' width='12' height='22' rx='4' fill='#5B54F5'/>"
            "<rect x='24' y='22' width='12' height='34' rx='4' fill='#62B0F5'/>"
            "<rect x='42' y='10' width='12' height='46' rx='4' fill='#5CE8B5'/>"
            "<path d='M8 28 L30 16 L50 6 L72 3' stroke='#FFC857' stroke-width='3.5' fill='none' "
            "stroke-linecap='round'/><circle cx='72' cy='3' r='3.5' fill='#FFC857'/></svg>")
    wave = ("<svg viewBox='0 0 100 50'><path d='M4 40 Q25 2 45 28 T96 8' stroke='#7C7CFF' stroke-width='4.5' "
            "fill='none' stroke-linecap='round'/><circle cx='45' cy='28' r='5.5' fill='#5CE8B5'/>"
            "<circle cx='96' cy='8' r='5.5' fill='#FFC857'/></svg>")
    items = [
        _dc(face(C["mint"], "M18 38 Q32 54 46 38"), "6vw", -8, 7, 0, left="11%", top="20%"),
        _dc(face(C["sky"], "M20 40 Q32 48 44 40"), "5vw", 8, 8, 2, right="12%", top="15%"),
        _dc(face(C["amber"], "M22 43 H42"), "4.6vw", -6, 9, 4, left="21%", bottom="14%"),
        _dc(face(C["red"], "M20 47 Q32 36 44 47"), "5.2vw", 10, 7.5, 1, right="18%", bottom="17%"),
        _dc(bars, "7vw", -8, 10, 3, left="6%", bottom="38%"),
        _dc(wave, "9vw", 6, 9, 5, right="6%", top="48%"),
        _dc(_bub(C["indigo"]), "3.6vw", 0, 11, 0, left="30%", top="12%"),
        _dc(_bub(C["sky"]), "2.4vw", 0, 8, 3, right="30%", top="26%"),
        _dc(_bub(C["mint"]), "3vw", 0, 12, 6, left="34%", bottom="9%"),
        _dc(_bub(C["peri"]), "4vw", 0, 10, 2, right="27%", bottom="8%"),
        _dc(_bub(C["amber"]), "1.8vw", 0, 9, 4, left="4%", top="30%"),
    ]
    stars = "".join(f'<div class="sp" style="left:{x}%;top:{y}%;font-size:{z}px;animation-delay:-{d}s">{g}</div>'
                    for x, y, z, d, g in [(26, 30, 22, 0, "✦"), (72, 34, 18, 1.2, "✧"), (16, 46, 16, 2, "✦"),
                                          (82, 70, 24, 0.6, "✦"), (60, 12, 16, 1.8, "✧"), (40, 80, 18, 2.4, "✦"),
                                          (90, 22, 14, 0.9, "✧")])
    st.markdown("""<style>
.block-container{padding-left:2rem!important;position:relative;z-index:1;}
[data-testid="stForm"]{border:1px solid rgba(255,255,255,.24);border-radius:20px;
 background:linear-gradient(160deg,rgba(255,255,255,.15),rgba(255,255,255,.05));padding:24px;
 box-shadow:0 20px 60px rgba(0,0,0,.35),inset 0 1px 0 rgba(255,255,255,.2);}
[data-testid="stFormSubmitButton"] button{width:100%;border:0;border-radius:12px;padding:.7rem;font-weight:600;color:#fff;
 background:linear-gradient(90deg,#5B54F5,#62B0F5)!important;box-shadow:0 0 24px rgba(98,176,245,.4);transition:.2s;}
[data-testid="stFormSubmitButton"] button:hover{transform:translateY(-2px);filter:brightness(1.1);color:#fff;}
.dc{position:fixed;pointer-events:none;z-index:0;opacity:.8;animation:fl 7s ease-in-out infinite;}
.dc svg{width:100%;height:100%;}
.sp{position:fixed;pointer-events:none;z-index:0;color:#fff;animation:tw 3.2s ease-in-out infinite;}
.bob{animation:bob 3.2s ease-in-out infinite;}
@keyframes fl{0%,100%{transform:translateY(0) rotate(var(--r))}50%{transform:translateY(-20px) rotate(calc(var(--r) + 7deg))}}
@keyframes tw{0%,100%{opacity:.2;transform:scale(.7)}50%{opacity:1;transform:scale(1.25)}}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
</style>""" + "".join(items) + stars, unsafe_allow_html=True)
    _l, mid, _r = st.columns([1, 1.1, 1])
    with mid:
        img = (f'<img class="bob" src="data:image/png;base64,{LOGO}" style="width:96px;height:96px;border-radius:50%;'
               'background:#EAF7F6;padding:6px;margin-bottom:12px">') if LOGO else ""
        st.markdown('<div style="text-align:center;margin-top:7vh">' + img +
                    '<div class="logo" style="justify-content:center;font-size:40px">Churn<i>Sense</i> AI</div>'
                    '<p style="color:#A3AED9;font-size:17px;margin:6px 0 18px">Halo, selamat datang! 👋<br>Masuk untuk melanjutkan</p></div>',
                    unsafe_allow_html=True)
        t_in, t_up = st.tabs(["Masuk", "Daftar"])
        with t_in:
            with st.form("login"):
                u_in = st.text_input("Username", key="u_in")
                p_in = st.text_input("Password", type="password", key="p_in")
                ok = st.form_submit_button("Masuk 🚀")
            if ok:
                uname = u_in.strip().lower()
                acc = _check(uname, p_in)
                if acc:
                    _enter(uname, acc)
                else:
                    st.error("Username atau password salah.")
        with t_up:
            with st.form("signup"):
                n_up = st.text_input("Nama lengkap", key="n_up")
                u_up = st.text_input("Username", key="u_up", help="3 sampai 20 karakter: huruf kecil, angka, atau _")
                p_up = st.text_input("Password", type="password", key="p_up", help="Minimal 6 karakter")
                c_up = st.text_input("Ulangi password", type="password", key="c_up")
                reg = st.form_submit_button("Buat akun ✨")
            if reg:
                uname = u_up.strip().lower()
                if not re.fullmatch(r"[a-z0-9_]{3,20}", uname):
                    st.error("Username harus 3 sampai 20 karakter: huruf kecil, angka, atau _.")
                elif len(p_up) < 6:
                    st.error("Password minimal 6 karakter.")
                elif p_up != c_up:
                    st.error("Konfirmasi password tidak sama.")
                else:
                    err = _register(n_up, uname, p_up)
                    if err:
                        st.error(err)
                    else:
                        _enter(uname, _load_users()[uname])
        st.markdown('<p style="text-align:center;color:#A3AED9;font-size:14px;margin-top:6px">'
                    '✨ Prediksi churn pelanggan, lebih mudah dan lebih cepat</p>', unsafe_allow_html=True)
    st.stop()

# ---------- Model siap dipakai (setelah login) ----------
if "res" not in _box:
    with st.spinner("Menyiapkan model..."):
        _box["thread"].join()
if "res" in _box:
    model, scaler, cols = _box["res"]
    load_error = None
else:
    import sys
    try:
        import keras as _k
        ver = f"[app v3] Keras {_k.__version__}, Python {sys.version.split()[0]}"
    except Exception:
        ver = "[app v3]"
    model, scaler, cols, load_error = None, None, None, f"{ver}\n{_box.get('err')}"

# ---------- Navigasi + header ----------
with st.container(key="nav"):
    for i, n in enumerate(PAGES):
        st.button(" ", key=f"nav_{i}", on_click=goto, args=(n,))
    st.button(" ", key="nav_set", on_click=goto, args=("Pengaturan",))
    st.button(" ", key="nav_out", on_click=logout)

TITLES = {"Dashboard": "Customer Churn Insights", "Prediksi": "Prediksi Churn Pelanggan",
          "Analisis Model": "Analisis Model ANN", "Pipeline Data": "Pipeline Data",
          "Saran Retensi": "Saran Retensi", "Threshold": "Tuning Threshold", "Pengaturan": "Pengaturan"}
with st.container(key="hdr"):
    hl, hs, _sp, hm, hb, ht, hu = st.columns([2.3, 3.6, 2.6, 1.5, 0.55, 1.9, 0.55])
    hl.markdown('<div class="logo">Churn<i>Sense</i> AI</div>', unsafe_allow_html=True)
    q = hs.text_input("Cari", key="q", placeholder="Cari halaman atau fitur...", label_visibility="collapsed")
    with hm.container(key="mdl"):
        with st.popover("ANN + SMOTE"):
            st.markdown("**Model aktif**  \nANN + SMOTE (hasil tuning)")
            st.markdown("Arsitektur 128 → 64 → 32 → 16 → 1  \nDropout 0,3 · L2 0,001  \n"
                        f"Threshold keputusan {THR_TXT}")
            st.markdown("**Metrik data test**  \nAccuracy 79,09% · Recall 67,62%  \nF1 63,23% · ROC-AUC 84,14%")
            st.caption("Model pembanding (baseline dan Random Oversampling) hanya dievaluasi di notebook, "
                       "jadi tidak tersedia untuk prediksi di sini.")
            st.button("Lihat perbandingan model", key="mdl_cmp", on_click=goto, args=("Analisis Model",))
    with hb.container(key="bell"):
        with st.popover("Notifikasi"):
            st.markdown("**Notifikasi**  \n" + ("✅ Model ANN aktif" if model is not None else "⚠️ Model belum dimuat")
                        + f"  \n🎯 Threshold keputusan {THR_TXT}")
    ht.markdown(f'<div class="utxt"><b title="{html.escape(st.session_state.pname)}">'
                f'{html.escape(st.session_state.pname)}</b><span>{html.escape(st.session_state.prole)}</span></div>', unsafe_allow_html=True)
    with hu.container(key="prof"):
        with st.popover("Profil"):
            st.markdown(f"**{st.session_state.pname}**  \n{st.session_state.prole}")
            st.button("Buka Pengaturan", key="pf_set", on_click=goto, args=("Pengaturan",))
            st.button("Keluar", key="pf_out", on_click=logout)

SEARCH = [
    ("Dashboard", "Ringkasan KPI, fitur berpengaruh, distribusi churn, segmen risiko", "Dashboard",
     "kpi accuracy recall f1 roc auc distribusi churn segmen risiko fitur tenure contract"),
    ("Prediksi", "Form data pelanggan dan probabilitas churn", "Prediksi", "prediksi form pelanggan gauge probabilitas risiko"),
    ("Analisis Model", "Confusion matrix, laporan klasifikasi, hyperparameter", "Analisis Model",
     "confusion matrix klasifikasi hyperparameter smote oversampling imbalance"),
    ("Pipeline Data", "Pembersihan, encoding, split, scaling, SMOTE", "Pipeline Data", "pipeline data cleaning encoding scaling split dataset"),
    ("Saran Retensi", "Saran berdasarkan fitur yang berpengaruh", "Saran Retensi", "saran retensi kontrak tenure tech support"),
    ("Tuning Threshold", "Tabel precision, recall, F1 tiap threshold", "Threshold", "threshold tuning precision recall f1 accuracy"),
    ("Pengaturan", "Profil dan threshold keputusan", "Pengaturan", "pengaturan profil nama jabatan threshold"),
]
if q.strip():
    words = q.lower().split()
    hits = [h for h in SEARCH if all(w in (h[0] + " " + h[1] + " " + h[3]).lower() for w in words)]
    with st.container(border=True):
        st.markdown(f'<div class="sub">Hasil pencarian: {len(hits)} ditemukan</div>', unsafe_allow_html=True)
        if not hits:
            st.info("Tidak ada hasil. Coba kata lain, misalnya: threshold, prediksi, atau confusion matrix.")
        for i, (title, desc, pg, _) in enumerate(hits):
            r1, r2 = st.columns([6, 1], vertical_alignment="center")
            r1.markdown(f"**{title}**  \n{desc}")
            r2.button("Buka", key=f"sr_{i}", on_click=goto, args=(pg,))
    st.stop()

st.markdown(f'<div class="ttl">{TITLES[page]}</div>', unsafe_allow_html=True)

# =============================
# DASHBOARD
# =============================
if page == "Dashboard":
    k = st.columns(4)
    kpi(k[0], "79,09%", "Accuracy")
    kpi(k[1], "67,62%", "Recall churn")
    kpi(k[2], "63,23%", "F1-Score")
    kpi(k[3], "84,14%", "ROC-AUC")
    st.write("")

    a, b = st.columns([5, 4])
    with a.container(border=True):
        st.markdown('<div class="sub">Fitur Paling Berpengaruh</div>', unsafe_allow_html=True)
        fi = [("tenure", .1293), ("Monthly<br>Charges", .1169), ("Contract<br>2 tahun", .0442),
              ("Contract<br>1 tahun", .0175), ("Total<br>Charges", .0129), ("Tech<br>Support", .0103),
              ("Online<br>Security", .0086)]
        fig = go.Figure(go.Bar(x=[x for x, _ in fi], y=[y for _, y in fi], width=.55,
                               marker_color=[C["sky"]] + ["rgba(91,84,245,.38)"] * 6))
        fig.add_annotation(x=0, y=.1293, text="<b>tenure</b> 0,129", bgcolor="white", borderpad=5,
                           font=dict(color="#06122E", size=12), showarrow=True, arrowhead=0,
                           arrowcolor="white", ax=0, ay=-34)
        fig.update_yaxes(range=[0, .16])
        st.plotly_chart(style(fig, 330), use_container_width=True)
    with b.container(border=True):
        st.markdown('<div class="sub">Distribusi Churn</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Pie(labels=["Tidak churn (73,5%)", "Churn (26,5%)"], values=[5174, 1869], hole=.75,
                               marker=dict(colors=[C["indigo"], C["mint"]], line=dict(color="#050B1F", width=3)),
                               textinfo="none", sort=False))
        fig.add_annotation(text="26,5%", showarrow=False, font=dict(size=44, color=C["text"]))
        st.plotly_chart(style(fig, 330).update_layout(legend=dict(orientation="v", x=1, y=.5)),
                        use_container_width=True)

    c, d = st.columns([5, 4])
    with c.container(border=True):
        h1, h2 = st.columns([3, 1])
        h1.markdown('<div class="sub">Metrik vs Threshold</div>', unsafe_allow_html=True)
        pick = h2.selectbox("Metrik", ["Semua metrik", "Precision", "Recall", "F1-Score"],
                            label_visibility="collapsed")
        fig = go.Figure()
        for n, (y, col) in series.items():
            if pick in ("Semua metrik", n):
                fig.add_scatter(x=t, y=y, name=n, mode="lines+markers", line=dict(color=col, width=3))
        fig.add_vline(x=TUNED, line_dash="dot", line_color=C["mute"])
        fig.add_annotation(x=TUNED, y=.6322, text="Threshold 0,65 · F1 0,632", bgcolor="white", borderpad=5,
                           font=dict(color="#06122E", size=12), showarrow=True, arrowhead=0,
                           arrowcolor="white", ax=0, ay=-48)
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(style(fig, 330), use_container_width=True)
    with d:
        with st.container(border=True):
            st.markdown('<div class="sub">Segmen Risiko</div>', unsafe_allow_html=True)
            segs = [("Rendah", "&lt; 30%", C["mint"], "M18 38 Q32 54 46 38"),
                    ("Sedang", "30–65%", C["sky"], "M20 40 Q32 48 44 40"),
                    ("Tinggi", "65–85%", C["amber"], "M22 43 H42"),
                    ("Kritis", "≥ 85%", C["red"], "M20 47 Q32 36 44 47")]
            st.markdown('<div style="display:flex;justify-content:space-around;margin-top:8px">' + "".join(
                f'<div style="text-align:center">{face(col, m)}<div style="font-size:18px;margin-top:6px">{n}</div>'
                f'<div style="color:{C["mute"]};font-size:13px">{r}</div></div>' for n, r, col, m in segs)
                        + "</div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="sub">Ringkasan Model</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="rt"><span>Status model</span><b>{"Aktif" if model is not None else "Belum dimuat"}</b></div>'
                        f'<div class="rt"><span>Threshold keputusan</span><b>{THR_TXT}</b></div>',
                        unsafe_allow_html=True)

# =============================
# PREDIKSI
# =============================
elif page == "Prediksi":
    if load_error:
        st.error("Model belum bisa dimuat. Pastikan model_churn.keras, scaler.pkl, dan kolom.pkl "
                 "ada di folder yang sama dengan app.py.")
        st.code(f"{load_error}\nFolder: {BASE}\nIsi: {[p.name for p in BASE.iterdir()]}")
        st.stop()

    left, right = st.columns([5, 4])
    with left.container(border=True):
        st.markdown('<div class="sub">Data Pelanggan</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        yn = ["No", "Yes"]
        add = ["No", "Yes", "No internet service"]
        d = {}
        d["gender"] = c1.selectbox("Gender", ["Female", "Male"])
        d["SeniorCitizen"] = int(c2.selectbox("Senior citizen", ["No", "Yes"]) == "Yes")
        d["Partner"] = c3.selectbox("Partner", yn)
        d["Dependents"] = c1.selectbox("Dependents", yn)
        d["tenure"] = c2.number_input("Tenure (bulan)", 0, 72, 12)
        d["PhoneService"] = c3.selectbox("Phone service", ["Yes", "No"])
        d["MultipleLines"] = c1.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        d["InternetService"] = c2.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        d["OnlineSecurity"] = c3.selectbox("Online security", add)
        d["OnlineBackup"] = c1.selectbox("Online backup", add)
        d["DeviceProtection"] = c2.selectbox("Device protection", add)
        d["TechSupport"] = c3.selectbox("Tech support", add)
        d["StreamingTV"] = c1.selectbox("Streaming TV", add)
        d["StreamingMovies"] = c2.selectbox("Streaming movies", add)
        d["Contract"] = c3.selectbox("Kontrak", ["Month-to-month", "One year", "Two year"])
        d["PaperlessBilling"] = c1.selectbox("Paperless billing", ["Yes", "No"])
        d["PaymentMethod"] = c2.selectbox("Metode bayar", ["Electronic check", "Mailed check",
                                                          "Bank transfer (automatic)", "Credit card (automatic)"])
        d["MonthlyCharges"] = c3.number_input("Monthly charges", 0.0, 200.0, 70.0, step=0.5)
        d["TotalCharges"] = c1.number_input("Total charges", 0.0, 20000.0,
                                            float(d["tenure"] * d["MonthlyCharges"]), step=10.0)
        go_pred = st.button("Prediksi churn")

    with right.container(border=True):
        st.markdown('<div class="sub">Hasil Prediksi</div>', unsafe_allow_html=True)
        if go_pred:
            p = float(model.predict(encode(d).values.astype("float32"), verbose=0)[0][0])
            name, col, tip = tier(p)
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(color=C["text"])),
                gauge=dict(axis=dict(range=[0, 100], tickcolor=C["mute"]), bar=dict(color=col),
                           bgcolor="rgba(255,255,255,.05)", borderwidth=0,
                           threshold=dict(line=dict(color="white", width=3), value=THRESHOLD * 100))))
            st.plotly_chart(style(fig, 260), use_container_width=True)
            verdict = "Diprediksi CHURN" if p >= THRESHOLD else "Diprediksi TIDAK churn"
            st.markdown(f'<div class="res" style="color:{col}">{verdict}</div>', unsafe_allow_html=True)
            st.markdown(f"**Tingkat risiko: {name}**")
            st.write(tip)
            st.caption(f"Threshold keputusan: {THR_TXT}")
        else:
            st.info("Isi data pelanggan lalu klik **Prediksi churn**.")

# =============================
# ANALISIS MODEL
# =============================
elif page == "Analisis Model":
    a, b = st.columns([5, 4])
    with a.container(border=True):
        st.markdown('<div class="sub">Confusion Matrix (data test)</div>', unsafe_allow_html=True)
        z = [[646, 130], [91, 190]]
        fig = go.Figure(go.Heatmap(z=z, x=["Tidak churn", "Churn"], y=["Tidak churn", "Churn"],
                                   text=z, texttemplate="%{text}", textfont=dict(size=22, color="white"),
                                   colorscale=[[0, "#0B1A4A"], [1, C["indigo"]]], showscale=False))
        fig.update_yaxes(autorange="reversed", title="Aktual")
        fig.update_xaxes(title="Prediksi")
        st.plotly_chart(style(fig, 320), use_container_width=True)
    with b.container(border=True):
        st.markdown('<div class="sub">Laporan Klasifikasi (data test)</div>', unsafe_allow_html=True)
        rep = pd.DataFrame({"Kelas": ["Tidak churn", "Churn"], "Precision": [.88, .59],
                            "Recall": [.83, .68], "F1": [.85, .63], "Support": [776, 281]})
        st.markdown(rep.to_html(index=False, classes="tbl"), unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="sub">Hyperparameter Terbaik</div>', unsafe_allow_html=True)
        st.write("Arsitektur **128 → 64 → 32 → 16 → 1**, dropout **0,3**, L2 **0,001**, "
                 "learning rate **0,00327**, threshold **0,65**.")

    with st.container(border=True):
        st.markdown('<div class="sub">Perbandingan Penanganan Imbalance (data validasi)</div>',
                    unsafe_allow_html=True)
        cmp = pd.DataFrame({
            "Model": ["Baseline (tanpa oversampling)", "ANN + SMOTE", "ANN + Random Oversampling"],
            "Accuracy": [.7964, .7642, .7434], "Precision": [.6316, .5392, .5103],
            "Recall": [.5571, .7607, .8000], "F1": [.5920, .6311, .6231], "ROC-AUC": [.8457, .8388, .8428]})
        st.markdown(cmp.to_html(index=False, classes="tbl"), unsafe_allow_html=True)

# =============================
# PIPELINE DATA
# =============================
elif page == "Pipeline Data":
    steps = [("Dataset", "7.043 pelanggan, 21 kolom. Churn 26,5% (1.869), tidak churn 73,5% (5.174)."),
             ("Pembersihan", "TotalCharges diubah ke angka, 11 baris kosong (tenure = 0) diisi 0, customerID dibuang. "
                             "22 baris duplikat dipertahankan karena ID pelanggan semuanya unik."),
             ("Encoding", "Kolom biner dipetakan ke 0/1, 10 kolom kategori di-one-hot (drop_first). Hasil: 30 fitur."),
             ("Pembagian data", "70:15:15 dengan stratify. Train 4.930, validasi 1.056, test 1.057."),
             ("Scaling", "StandardScaler pada tenure, MonthlyCharges, dan TotalCharges. Hanya di-fit pada data train."),
             ("Imbalance", "SMOTE pada data train: kelas 0 dan 1 masing-masing 3.622 (total 7.244).")]
    with st.container(border=True):
        st.markdown('<div class="sub">Tahapan Pemrosesan Data</div>' + "".join(
            f'<div class="rt"><span>{a}</span><p style="max-width:78%;margin:0;text-align:right">{b}</p></div>'
            for a, b in steps), unsafe_allow_html=True)

# =============================
# SARAN RETENSI
# =============================
elif page == "Saran Retensi":
    tips = [("Kontrak jangka panjang", "Jenis kontrak termasuk fitur paling berpengaruh pada prediksi. "
                                       "Evaluasi insentif agar pelanggan berisiko beralih ke kontrak tahunan."),
            ("Pelanggan baru", "Tenure adalah fitur paling berpengaruh. Beri perhatian lebih pada pelanggan "
                               "dengan masa berlangganan pendek lewat onboarding dan kontak lanjutan."),
            ("Dukungan layanan", "TechSupport dan OnlineSecurity ikut memengaruhi prediksi. Pertimbangkan "
                                 "menawarkannya sebagai bagian dari paket retensi.")]
    cs = st.columns(3)
    for col, (h, t_) in zip(cs, tips):
        with col.container(border=True):
            st.markdown(f'<div class="sub">{h}</div>', unsafe_allow_html=True)
            st.write(t_)
    st.caption("Saran diturunkan dari permutation importance model. Itu menunjukkan fitur yang memengaruhi "
               "prediksi, bukan bukti sebab-akibat, jadi sebaiknya diuji lebih lanjut.")

# =============================
# THRESHOLD
# =============================
elif page == "Threshold":
    th = pd.DataFrame({"Threshold": t, "Accuracy": ACC, "Precision": series["Precision"][0],
                       "Recall": series["Recall"][0], "F1-Score": series["F1-Score"][0]})
    th["Keterangan"] = ["Dipilih (F1 tertinggi)" if abs(x - TUNED) < 1e-9 else "" for x in t]
    with st.container(border=True):
        st.markdown('<div class="sub">Hasil Tuning Threshold (data validasi)</div>', unsafe_allow_html=True)
        st.markdown(th.to_html(index=False, classes="tbl"), unsafe_allow_html=True)

# =============================
# PENGATURAN
# =============================
elif page == "Pengaturan":
    a, b = st.columns(2)
    with a.container(border=True):
        st.markdown('<div class="sub">Profil</div>', unsafe_allow_html=True)
        st.text_input("Nama", key="pname")
        st.text_input("Jabatan", key="prole")
        st.caption("Nama dan jabatan tampil di pojok kanan atas.")
        st.caption(f"Masuk sebagai: {st.session_state.get('user', '-')}")
    with b.container(border=True):
        st.markdown('<div class="sub">Prediksi</div>', unsafe_allow_html=True)
        st.slider("Threshold keputusan churn", 0.30, 0.80, step=0.01, key="threshold")
        st.caption("Hasil tuning di notebook adalah 0,65 (F1 tertinggi). Threshold lebih rendah menaikkan recall "
                   "tetapi menurunkan precision.")
        st.button("Kembalikan ke 0,65", on_click=lambda: st.session_state.update(threshold=TUNED))