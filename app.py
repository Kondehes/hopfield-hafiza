import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="BIST Sniper Radar V2", page_icon="🎯", layout="wide")

# --- HİSSE LİSTELERİ ---
BIST_30 = [
    "AKBNK.IS", "ALARK.IS", "ARCLK.IS", "ASELS.IS", "ASTOR.IS", "BIMAS.IS",
    "BRSAN.IS", "DOAS.IS", "EKGYO.IS", "ENKAI.IS", "EREGL.IS", "FROTO.IS",
    "GARAN.IS", "GUBRF.IS", "HEKTS.IS", "ISCTR.IS", "KCHOL.IS", "KONTR.IS",
    "KOZAL.IS", "KRDMD.IS", "MGROS.IS", "ODAS.IS", "OYAKC.IS", "PETKM.IS",
    "PGSUS.IS", "SAHOL.IS", "SASA.IS", "SISE.IS", "TCELL.IS", "THYAO.IS",
    "TOASO.IS", "TUPRS.IS", "YKBNK.IS"
]

BIST_100 = sorted(list(set(BIST_30 + [
    "AEFES.IS", "AGHOL.IS", "AHGAZ.IS", "AKCNS.IS", "AKFGY.IS", "AKFYE.IS",
    "AKSA.IS", "AKSEN.IS", "ALFAS.IS", "ANHYT.IS", "ANSGR.IS", "BERA.IS",
    "BFREN.IS", "BIENY.IS", "BRYAT.IS", "BTCIM.IS", "CANTE.IS", "CCOLA.IS",
    "CIMSA.IS", "CWENE.IS", "DEVA.IS", "DOHOL.IS", "ECILC.IS", "ECZYT.IS",
    "EGEEN.IS", "ENERY.IS", "ENJSA.IS", "EUPWR.IS", "EUREN.IS", "GESAN.IS",
    "GOLTS.IS", "HALKB.IS", "ISGYO.IS", "ISMEN.IS", "IZENR.IS", "KAYSE.IS",
    "KCAER.IS", "KLSER.IS", "KONYA.IS", "KOZAA.IS", "MAVI.IS", "MIATK.IS",
    "OTKAR.IS", "PENTA.IS", "QUAGR.IS", "REEDR.IS", "SDTTR.IS", "SKBNK.IS",
    "SMRTG.IS", "SOKM.IS", "TABGD.IS", "TAVHL.IS", "TKFEN.IS", "TMSN.IS",
    "TSKB.IS", "TTKOM.IS", "TTRAK.IS", "TUKAS.IS", "TURSG.IS", "ULKER.IS",
    "VAKBN.IS", "VESBE.IS", "VESTL.IS", "YEOTK.IS", "YYLGD.IS", "ZOREN.IS"
])))

# --- TEKNİK ANALİZ & GERÇEK 4H DÖNÜŞTÜRÜCÜ ---
def process_dataframe(df, is_4h=False):
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.empty:
        return None

    # Gerçek 4 Saatlik Mum Birleştirme
    if is_4h:
        df = df.resample("4h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna()

    if len(df) < 55:
        return None

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    df["VolMA20"] = df["Volume"].rolling(window=20).mean()
    df["VolRatio"] = df["Volume"] / df["VolMA20"].replace(0, np.nan)
    return df

# --- OTOMATİK DESTEK & DİRENÇ BULUCU ---
def find_support_resistance(df, lookback=80):
    sub = df.tail(lookback)
    son_fiyat = sub["Close"].iloc[-1]
    highs = sub["High"]
    lows = sub["Low"]

    # 5 mumluk yerel zirve ve dipler (Pivotlar)
    piv_highs = highs[(highs == highs.rolling(5, center=True).max())].dropna().values
    piv_lows = lows[(lows == lows.rolling(5, center=True).min())].dropna().values

    direncler = sorted([p for p in piv_highs if p > son_fiyat * 1.005])
    destekler = sorted([p for p in piv_lows if p < son_fiyat * 0.995], reverse=True)

    en_yakin_direnc = direncler[0] if direncler else sub["High"].max()
    en_yakin_destek = destekler[0] if destekler else sub["Low"].min()
    return round(en_yakin_destek, 2), round(en_yakin_direnc, 2)

# --- BACKTEST MOTORU ---
def run_backtest(df, rsi_min, rsi_max, vol_mult, tp_pct, sl_pct):
    signals = (
        (df["Close"] > df["EMA50"]) &
        (df["EMA20"] > df["EMA50"]) &
        (df["RSI"] >= rsi_min) & (df["RSI"] <= rsi_max) &
        (df["VolRatio"] >= vol_mult)
    )
    wins, losses = 0, 0
    for idx in df.index[signals].tolist():
        pos = df.index.get_loc(idx)
        if pos + 1 >= len(df):
            continue
        entry = df["Close"].iloc[pos]
        tp_price = entry * (1 + tp_pct / 100)
        sl_price = entry * (1 - sl_pct / 100)

        for _, row in df.iloc[pos + 1 : pos + 15].iterrows():
            if row["Low"] <= sl_price:
                losses += 1
                break
            if row["High"] >= tp_price:
                wins += 1
                break

    total = wins + losses
    win_rate = (wins / total * 100) if total > 0 else 0.0
    return total, round(win_rate, 1)

# --- HIZLI TOPLU VERİ İNDİRME ---
@st.cache_data(ttl=900)
def batch_fetch(tickers_tuple, period, interval, is_4h):
    tickers = list(tickers_tuple)
    raw = yf.download(tickers, period=period, interval=interval, group_by="ticker", threads=True, progress=False)
    data_dict = {}
    
    if len(tickers) == 1:
        t = tickers[0]
        df_t = raw[t] if isinstance(raw.columns, pd.MultiIndex) and t in raw.columns.levels[0] else raw
        processed = process_dataframe(df_t, is_4h=is_4h)
        if processed is not None:
            data_dict[t] = processed
    else:
        for t in tickers:
            try:
                if t in raw.columns.levels[0]:
                    processed = process_dataframe(raw[t], is_4h=is_4h)
                    if processed is not None:
                        data_dict[t] = processed
            except Exception:
                continue
    return data_dict

# --- TELEGRAM GÖNDERİCİ ---
# --- TELEGRAM GÖNDERİCİ (GÜVENLİ V2) ---
def send_telegram(token, chat_id, message):
    token = token.strip()
    chat_id = chat_id.strip()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            return True, "Başarılı"
        return False, f"Telegram Hatası ({r.status_code}): {r.text}"
    except Exception as e:
        return False, f"Bağlantı Hatası: {e}"

# --- SOL KONTROL PANELİ ---
st.sidebar.title("🎛️ Sniper Kontrol V2")
liste_secim = st.sidebar.selectbox("Tarama Havuzu", ["BIST 30", "BIST 100 (Hızlı Toplu)", "Özel Liste"])
if liste_secim == "Özel Liste":
    ozel = st.sidebar.text_input("Hisseler (virgülle)", "THYAO,MGROS,TCELL,AKBNK,DEVA")
    tickers = [x.strip().upper() + ".IS" for x in ozel.split(",") if x.strip()]
elif liste_secim == "BIST 30":
    tickers = BIST_30
else:
    tickers = BIST_100

zaman = st.sidebar.radio("Zaman Dilimi", ["Günlük (1D)", "4 Saatlik (Gerçek 4H)"])
is_4h = "4H" in zaman
interval = "1h" if is_4h else "1d"
period = "3mo" if is_4h else "1y"

st.sidebar.markdown("---")
rsi_band = st.sidebar.slider("İdeal RSI Bandı", 20, 85, (45, 68))
vol_mult = st.sidebar.slider("Min. Hacim Çarpanı (x Ort.)", 0.5, 3.0, 1.2, 0.1)
tp_pct = st.sidebar.number_input("Kâr Al (Take Profit %)", 1.0, 30.0, 6.0, 0.5)
sl_pct = st.sidebar.number_input("Zarar Kes (Stop Loss %)", 1.0, 15.0, 3.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.subheader("📲 Telegram Ayarları")
tg_token = st.sidebar.text_input("Bot Token", type="password", placeholder="123456:ABC-DEF...")
tg_chat_id = st.sidebar.text_input("Chat ID", placeholder="Örn: 987654321")

# --- ÜST BAR: XU100 ENDEKS KALKANI ---
st.title("🎯 BIST Sniper Komuta Merkezi V2")
xu_dict = batch_fetch(("XU100.IS",), "6mo", "1d", False)
if "XU100.IS" in xu_dict:
    xu100 = xu_dict["XU100.IS"]
    son_xu, onceki_xu = xu100.iloc[-1], xu100.iloc[-2]
    xu_degisim = ((son_xu["Close"] - onceki_xu["Close"]) / onceki_xu["Close"]) * 100
    durum = "🟢 GÜVENLİ (EMA50 Üstü)" if son_xu["Close"] > son_xu["EMA50"] else "🔴 RİSKLİ (EMA50 Altı)"

    c1, c2, c3 = st.columns(3)
    c1.metric("BIST 100 (XU100)", f"{son_xu['Close']:,.0f}", f"{xu_degisim:.2f}%")
    c2.metric("Endeks RSI (14)", f"{son_xu['RSI']:.1f}")
    c3.metric("Piyasa Kalkanı", durum)

st.markdown("---")

# --- TARAMA BUTONU ---
if st.button("🚀 Piyasayı Toplu Tara", type="primary", use_container_width=True):
    with st.spinner(f"{len(tickers)} hisse toplu çekiliyor ve analiz ediliyor..."):
        data_map = batch_fetch(tuple(tickers), period, interval, is_4h)
        sonuclar = []

        for t, df in data_map.items():
            son, onceki = df.iloc[-1], df.iloc[-2]
            degisim = ((son["Close"] - onceki["Close"]) / onceki["Close"]) * 100

            skor = 0.0
            if son["Close"] > son["EMA50"]: skor += 3.0
            if son["EMA20"] > son["EMA50"]: skor += 2.0
            if rsi_band[0] <= son["RSI"] <= rsi_band[1]: skor += 2.5
            if son["VolRatio"] >= vol_mult: skor += 2.5

            islem_sayisi, win_rate = run_backtest(df, rsi_band[0], rsi_band[1], vol_mult, tp_pct, sl_pct)
            destek, direnc = find_support_resistance(df)

            sonuclar.append({
                "Hisse": t.replace(".IS", ""),
                "Fiyat": round(son["Close"], 2),
                "Değişim (%)": round(degisim, 2),
                "RSI": round(son["RSI"], 1),
                "Hacim (x)": round(son["VolRatio"], 2),
                "Destek": destek,
                "Direnç": direnc,
                "Güven Skoru": skor,
                "Backtest (%)": win_rate,
                "Test": islem_sayisi
            })

        st.session_state["tarama_df"] = pd.DataFrame(sonuclar).sort_values(by=["Güven Skoru", "Backtest (%)"], ascending=False)
        st.session_state["data_map"] = data_map

# --- SONUÇ TABLOSU VE GRAFİK ODASI ---
if "tarama_df" in st.session_state and not st.session_state["tarama_df"].empty:
    res_df = st.session_state["tarama_df"]
    data_map = st.session_state["data_map"]

    st.subheader(f"📋 Tarama Sonuçları ({len(res_df)} Hisse)")
    st.dataframe(res_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("📊 Analiz & Grafik Odası")
    
    col_sec, col_tg = st.columns([3, 1])
    with col_sec:
        secilen = st.selectbox("Grafiğini İncelemek İstediğin Hisse:", res_df["Hisse"].tolist())
    
    row_info = res_df[res_df["Hisse"] == secilen].iloc[0]
    df_plot = data_map[secilen + ".IS"].tail(100)
    son_fiyat = df_plot["Close"].iloc[-1]
    tp_seviye = round(son_fiyat * (1 + tp_pct / 100), 2)
    sl_seviye = round(son_fiyat * (1 - sl_pct / 100), 2)
    destek, direnc = row_info["Destek"], row_info["Direnç"]

    with col_tg:
        st.write("")
        st.write("")
        if st.button("📲 Telegram'a Gönder", use_container_width=True):
            if tg_token and tg_chat_id:
                msg = (
                    f"🎯 *BIST SNIPER SİNYALİ: #{secilen}*\n"
                    f"⏱ Periyot: {zaman}\n"
                    f"💰 Fiyat: `{son_fiyat:.2f} TL` (%{row_info['Değişim (%)']})\n"
                    f"⭐ Güven Skoru: *{row_info['Güven Skoru']}/10*\n"
                    f"🧪 Backtest Başarı: *%{row_info['Backtest (%)']}* ({row_info['Test']} işlem)\n"
                    f"📊 RSI: `{row_info['RSI']}` | Hacim: `{row_info['Hacim (x)']}x`\n"
                    f"──────────────\n"
                    f"🟢 Hedef (TP): `{tp_seviye} TL`\n"
                    f"🔴 Stop (SL): `{sl_seviye} TL`\n"
                    f"📏 Destek: `{destek} TL` | Direnç: `{direnc} TL`"
                )
                ok, bilgi = send_telegram(tg_token, tg_chat_id, msg)
                if ok:
                    st.success("Sinyal Telegram'a fırlatıldı! 🚀")
                else:
                    st.error(bilgi)
            else:
                st.warning("Önce sol menüden Telegram Bot Token ve Chat ID gir Şef!")

    # Grafik Çizimi
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.75, 0.25])

    fig.add_trace(go.Candlestick(
        x=df_plot.index, open=df_plot["Open"], high=df_plot["High"],
        low=df_plot["Low"], close=df_plot["Close"], name="Fiyat"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["EMA20"], line=dict(color="#00E5FF", width=1.5), name="EMA 20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["EMA50"], line=dict(color="#FF9100", width=2), name="EMA 50"), row=1, col=1)

    # TP / SL ve Destek / Direnç Çizgileri
    fig.add_hline(y=tp_seviye, line_dash="dash", line_color="#00E676", annotation_text=f"Hedef (+%{tp_pct}): {tp_seviye}", row=1, col=1)
    fig.add_hline(y=sl_seviye, line_dash="dash", line_color="#FF1744", annotation_text=f"Stop (-%{sl_pct}): {sl_seviye}", row=1, col=1)
    fig.add_hline(y=direnc, line_dash="dot", line_color="#FFD600", annotation_text=f"Direnç: {direnc}", annotation_position="top left", row=1, col=1)
    fig.add_hline(y=destek, line_dash="dot", line_color="#29B6F6", annotation_text=f"Destek: {destek}", annotation_position="bottom left", row=1, col=1)

    # RSI Paneli
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["RSI"], line=dict(color="#D500F9", width=1.5), name="RSI 14"), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="gray", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="gray", row=2, col=1)

    fig.update_layout(template="plotly_dark", height=650, xaxis_rangeslider_visible=False, title=f"{secilen} ({zaman}) - Destek/Direnç & Sniper Görünüm")
    st.plotly_chart(fig, use_container_width=True)
