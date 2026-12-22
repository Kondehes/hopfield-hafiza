import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="BIST Sniper Radar", page_icon="🎯", layout="wide")

# --- HİSSE LİSTELERİ ---
BIST_30 = [
    "AKBNK.IS", "ALARK.IS", "ARCLK.IS", "ASELS.IS", "ASTOR.IS", "BIMAS.IS",
    "BRSAN.IS", "DOAS.IS", "EKGYO.IS", "ENKAI.IS", "EREGL.IS", "FROTO.IS",
    "GARAN.IS", "GUBRF.IS", "HEKTS.IS", "ISCTR.IS", "KCHOL.IS", "KONTR.IS",
    "KOZAL.IS", "KRDMD.IS", "MGROS.IS", "ODAS.IS", "OYAKC.IS", "PETKM.IS",
    "PGSUS.IS", "SAHOL.IS", "SASA.IS", "SISE.IS", "TCELL.IS", "THYAO.IS",
    "TOASO.IS", "TUPRS.IS", "YKBNK.IS"
]

EKSTRA_BIST = [
    "TAVHL.IS", "DEVA.IS", "VESTL.IS", "TTKOM.IS", "HALKB.IS", "VAKBN.IS",
    "AEFES.IS", "CCOLA.IS", "DOHOL.IS", "ENJSA.IS", "GESAN.IS", "ISMEN.IS",
    "MAVI.IS", "MIATK.IS", "OTKAR.IS", "SOKM.IS", "TKFEN.IS", "ULKER.IS"
]

# --- TEKNİK HESAPLAMALAR ---
def calculate_indicators(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna().copy()
    
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    
    # RSI 14
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    
    # Hacim Ortalaması
    df["VolMA20"] = df["Volume"].rolling(window=20).mean()
    df["VolRatio"] = df["Volume"] / df["VolMA20"].replace(0, np.nan)
    return df

def run_backtest(df, rsi_min, rsi_max, vol_mult, tp_pct, sl_pct):
    signals = (
        (df["Close"] > df["EMA50"]) &
        (df["EMA20"] > df["EMA50"]) &
        (df["RSI"] >= rsi_min) & (df["RSI"] <= rsi_max) &
        (df["VolRatio"] >= vol_mult)
    )
    wins, losses = 0, 0
    idx_list = df.index[signals].tolist()
    
    for idx in idx_list:
        pos = df.index.get_loc(idx)
        if pos + 1 >= len(df):
            continue
        entry = df["Close"].iloc[pos]
        tp_price = entry * (1 + tp_pct / 100)
        sl_price = entry * (1 - sl_pct / 100)
        
        future = df.iloc[pos + 1 : pos + 15]
        for _, row in future.iterrows():
            if row["Low"] <= sl_price:
                losses += 1
                break
            if row["High"] >= tp_price:
                wins += 1
                break
                
    total = wins + losses
    win_rate = (wins / total * 100) if total > 0 else 0.0
    return total, round(win_rate, 1)

@st.cache_data(ttl=900)
def fetch_data(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty or len(df) < 55:
        return None
    return calculate_indicators(df)

# --- SOL KONTROL PANELİ ---
st.sidebar.title("🎛️ Sniper Kontrol Paneli")
liste_secim = st.sidebar.selectbox("Tarama Havuzu", ["BIST 30", "BIST 30 + Popüler", "Özel Liste"])
if liste_secim == "Özel Liste":
    ozel = st.sidebar.text_input("Hisseler (virgülle, örn: THYAO,MGROS,TCELL)", "THYAO,MGROS,TCELL,AKBNK,DEVA")
    tickers = [x.strip().upper() + ".IS" for x in ozel.split(",") if x.strip()]
elif liste_secim == "BIST 30":
    tickers = BIST_30
else:
    tickers = sorted(list(set(BIST_30 + EKSTRA_BIST)))

zaman = st.sidebar.radio("Zaman Dilimi", ["Günlük (1D)", "4 Saatlik (4H)"])
interval = "1d" if "1D" in zaman else "1h" # yfinance 4h yerine 1h çekip 4h resample edilir, başlangıç için 1d/1h stabil
period = "1y" if interval == "1d" else "3mo"

st.sidebar.markdown("---")
rsi_band = st.sidebar.slider("İdeal RSI Bandı", 20, 85, (45, 68))
vol_mult = st.sidebar.slider("Min. Hacim Çarpanı (x Ort.)", 0.5, 3.0, 1.2, 0.1)
tp_pct = st.sidebar.number_input("Kâr Al (Take Profit %)", 1.0, 30.0, 6.0, 0.5)
sl_pct = st.sidebar.number_input("Zarar Kes (Stop Loss %)", 1.0, 15.0, 3.0, 0.5)

# --- ÜST BAR: XU100 ENDEKS KALKANI ---
st.title("🎯 BIST Sniper Komuta Merkezi")
xu100 = fetch_data("XU100.IS", "6mo", "1d")
if xu100 is not None:
    son_xu = xu100.iloc[-1]
    onceki_xu = xu100.iloc[-2]
    xu_degisim = ((son_xu["Close"] - onceki_xu["Close"]) / onceki_xu["Close"]) * 100
    durum = "🟢 GÜVENLİ (Trend Yukarı)" if son_xu["Close"] > son_xu["EMA50"] else "🔴 RİSKLİ (EMA50 Altında)"
    
    c1, c2, c3 = st.columns(3)
    c1.metric("BIST 100 (XU100)", f"{son_xu['Close']:,.0f}", f"{xu_degisim:.2f}%")
    c2.metric("Endeks RSI (14)", f"{son_xu['RSI']:.1f}")
    c3.metric("Piyasa Kalkanı", durum)

st.markdown("---")

# --- TARAMA MOTORU ---
if st.button("🚀 Piyasayı Tara", type="primary", use_container_width=True):
    sonuclar = []
    bar = st.progress(0)
    
    for i, t in enumerate(tickers):
        df = fetch_data(t, period, interval)
        if df is not None:
            son = df.iloc[-1]
            onceki = df.iloc[-2]
            degisim = ((son["Close"] - onceki["Close"]) / onceki["Close"]) * 100
            
            # 10 üzerinden Güven Skoru
            skor = 0.0
            if son["Close"] > son["EMA50"]: skor += 3.0
            if son["EMA20"] > son["EMA50"]: skor += 2.0
            if rsi_band[0] <= son["RSI"] <= rsi_band[1]: skor += 2.5
            if son["VolRatio"] >= vol_mult: skor += 2.5
            
            islem_sayisi, win_rate = run_backtest(df, rsi_band[0], rsi_band[1], vol_mult, tp_pct, sl_pct)
            
            sonuclar.append({
                "Hisse": t.replace(".IS", ""),
                "Fiyat (TL)": round(son["Close"], 2),
                "Değişim (%)": round(degisim, 2),
                "RSI": round(son["RSI"], 1),
                "Hacim (x)": round(son["VolRatio"], 2),
                "Güven Skoru": skor,
                "Backtest Başarı (%)": win_rate,
                "Test İşlem": islem_sayisi
            })
        bar.progress((i + 1) / len(tickers))
        
    st.session_state["tarama_df"] = pd.DataFrame(sonuclar).sort_values(by="Güven Skoru", ascending=False)

# --- SONUÇ TABLOSU VE GRAFİK ODASI ---
if "tarama_df" in st.session_state and not st.session_state["tarama_df"].empty:
    res_df = st.session_state["tarama_df"]
    st.subheader("📋 Tarama Sonuçları")
    st.dataframe(res_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    st.subheader("📊 Analiz & Grafik Odası")
    secilen = st.selectbox("Grafiğini İncelemek İstediğin Hisse:", res_df["Hisse"].tolist())
    
    df_plot = fetch_data(secilen + ".IS", period, interval).tail(100)
    son_fiyat = df_plot["Close"].iloc[-1]
    tp_seviye = son_fiyat * (1 + tp_pct / 100)
    sl_seviye = son_fiyat * (1 - sl_pct / 100)
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.75, 0.25])
    
    # Mum Grafiği
    fig.add_trace(go.Candlestick(
        x=df_plot.index, open=df_plot["Open"], high=df_plot["High"],
        low=df_plot["Low"], close=df_plot["Close"], name="Fiyat"
    ), row=1, col=1)
    
    # EMA'lar
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["EMA20"], line=dict(color="#00E5FF", width=1.5), name="EMA 20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["EMA50"], line=dict(color="#FF9100", width=2), name="EMA 50"), row=1, col=1)
    
    # TP ve SL Çizgileri
    fig.add_hline(y=tp_seviye, line_dash="dash", line_color="#00E676", annotation_text=f"Hedef (+%{tp_pct}): {tp_seviye:.2f}", row=1, col=1)
    fig.add_hline(y=sl_seviye, line_dash="dash", line_color="#FF1744", annotation_text=f"Stop (-%{sl_pct}): {sl_seviye:.2f}", row=1, col=1)
    
    # RSI Paneli
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["RSI"], line=dict(color="#D500F9", width=1.5), name="RSI 14"), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="gray", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="gray", row=2, col=1)
    
    fig.update_layout(template="plotly_dark", height=650, xaxis_rangeslider_visible=False, title=f"{secilen} Teknik Görünüm")
    st.plotly_chart(fig, use_container_width=True)
