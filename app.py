import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="BIST Sniper Pro V3", page_icon="🎯", layout="wide")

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

# --- PRO İNDİKATÖR MOTORU ---
def process_dataframe(df, is_4h=False):
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.empty:
        return None

    if is_4h:
        df = df.resample("4h").agg({
            "Open": "first", "High": "max", "Low": "min",
            "Close": "last", "Volume": "sum"
        }).dropna()

    if len(df) < 60:
        return None

    # EMA'lar
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

    # RSI 14
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Sig"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Sig"]

    # ATR 14 (Dinamik Oynaklık)
    high_low = df["High"] - df["Low"]
    high_close = np.abs(df["High"] - df["Close"].shift())
    low_close = np.abs(df["Low"] - df["Close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(window=14).mean()

    # Hacim Oranı
    df["VolMA20"] = df["Volume"].rolling(window=20).mean()
    df["VolRatio"] = df["Volume"] / df["VolMA20"].replace(0, np.nan)
    return df

# --- DESTEK & DİRENÇ ---
def find_support_resistance(df, lookback=80):
    sub = df.tail(lookback)
    son_fiyat = sub["Close"].iloc[-1]
    highs, lows = sub["High"], sub["Low"]

    piv_highs = highs[(highs == highs.rolling(5, center=True).max())].dropna().values
    piv_lows = lows[(lows == lows.rolling(5, center=True).min())].dropna().values

    direncler = sorted([p for p in piv_highs if p > son_fiyat * 1.005])
    destekler = sorted([p for p in piv_lows if p < son_fiyat * 0.995], reverse=True)

    return (
        round(destekler[0], 2) if destekler else round(sub["Low"].min(), 2),
        round(direncler[0], 2) if direncler else round(sub["High"].max(), 2)
    )

# --- ATR BAZLI BACKTEST & SİNYAL İŞARETLEYİCİ ---
def run_pro_backtest(df, rsi_min, rsi_max, vol_mult, atr_sl, atr_tp):
    signals = (
        (df["Close"] > df["EMA50"]) &
        (df["EMA20"] > df["EMA50"]) &
        (df["MACD"] > df["MACD_Sig"]) &
        (df["RSI"] >= rsi_min) & (df["RSI"] <= rsi_max) &
        (df["VolRatio"] >= vol_mult)
    )
    wins, losses = 0, 0
    signal_dates = df.index[signals].tolist()

    for idx in signal_dates:
        pos = df.index.get_loc(idx)
        if pos + 1 >= len(df) or pd.isna(df["ATR"].iloc[pos]):
            continue
        entry = df["Close"].iloc[pos]
        atr = df["ATR"].iloc[pos]
        sl_price = entry - (atr * atr_sl)
        tp_price = entry + (atr * atr_tp)

        for _, row in df.iloc[pos + 1 : pos + 20].iterrows():
            if row["Low"] <= sl_price:
                losses += 1
                break
            if row["High"] >= tp_price:
                wins += 1
                break

    total = wins + losses
    win_rate = round((wins / total * 100), 1) if total > 0 else 0.0
    return total, win_rate, signal_dates

# --- TOPLU VERİ ÇEKİCİ ---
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

# --- SOL KONTROL PANELİ ---
st.sidebar.title("🎛️ Sniper Pro V3")
liste_secim = st.sidebar.selectbox("Tarama Havuzu", ["BIST 30", "BIST 100 (Toplu)", "Özel Liste"])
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
st.sidebar.subheader("🎯 Sinyal Filtreleri")
rsi_band = st.sidebar.slider("İdeal RSI Bandı", 20, 85, (45, 68))
vol_mult = st.sidebar.slider("Min. Hacim Çarpanı", 0.5, 3.0, 1.2, 0.1)

st.sidebar.markdown("---")
st.sidebar.subheader("🛡️ ATR Risk & Kasa Ayarı")
atr_sl = st.sidebar.number_input("Stop Çarpanı (x ATR)", 0.5, 4.0, 1.5, 0.1)
atr_tp = st.sidebar.number_input("Hedef Çarpanı (x ATR)", 1.0, 8.0, 3.0, 0.5)
kasa_tl = st.sidebar.number_input("Toplam Kasa (TL)", 1000, 10000000, 50000, 5000)
risk_pct = st.sidebar.slider("İşlem Başı Maks. Risk (%)", 0.5, 5.0, 2.0, 0.5)

# --- ÜST BAR: XU100 ENDEKS KALKANI ---
st.title("🎯 BIST Sniper Pro Terminal V3")
xu_dict = batch_fetch(("XU100.IS",), "6mo", "1d", False)
if "XU100.IS" in xu_dict:
    xu100 = xu_dict["XU100.IS"]
    son_xu, onceki_xu = xu100.iloc[-1], xu100.iloc[-2]
    xu_degisim = ((son_xu["Close"] - onceki_xu["Close"]) / onceki_xu["Close"]) * 100
    durum = "🟢 GÜVENLİ (Trend Yukarı)" if son_xu["Close"] > son_xu["EMA50"] else "🔴 RİSKLİ (EMA50 Altı)"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("BIST 100 (XU100)", f"{son_xu['Close']:,.0f}", f"{xu_degisim:.2f}%")
    c2.metric("Endeks RSI (14)", f"{son_xu['RSI']:.1f}")
    c3.metric("Piyasa Kalkanı", durum)
    c4.metric("Risk/Ödül Oranı (R:R)", f"1 : {round(atr_tp / atr_sl, 2)}")

# --- TARAMA BUTONU ---
if st.button("🚀 Piyasayı Tara & Analiz Et", type="primary", use_container_width=True):
    with st.spinner(f"{len(tickers)} hisse taranıyor, ATR ve Backtest hesaplanıyor..."):
        data_map = batch_fetch(tuple(tickers), period, interval, is_4h)
        sonuclar = []
        sinyal_haritasi = {}

        for t, df in data_map.items():
            son, onceki = df.iloc[-1], df.iloc[-2]
            degisim = ((son["Close"] - onceki["Close"]) / onceki["Close"]) * 100

            # 10 üzerinden Pro Güven Skoru
            skor = 0.0
            if son["Close"] > son["EMA50"]: skor += 2.5
            if son["EMA20"] > son["EMA50"]: skor += 1.5
            if son["MACD"] > son["MACD_Sig"]: skor += 2.0
            if rsi_band[0] <= son["RSI"] <= rsi_band[1]: skor += 2.0
            if son["VolRatio"] >= vol_mult: skor += 2.0

            islem_sayisi, win_rate, sig_dates = run_pro_backtest(df, rsi_band[0], rsi_band[1], vol_mult, atr_sl, atr_tp)
            destek, direnc = find_support_resistance(df)
            sinyal_haritasi[t] = sig_dates

            sonuclar.append({
                "Hisse": t.replace(".IS", ""),
                "Fiyat": round(son["Close"], 2),
                "Değişim (%)": round(degisim, 2),
                "Skor": skor,
                "Backtest (%)": win_rate,
                "Test": islem_sayisi,
                "RSI": round(son["RSI"], 1),
                "Hacim (x)": round(son["VolRatio"], 2),
                "MACD": "🟢 Al" if son["MACD"] > son["MACD_Sig"] else "🔴 Sat",
                "Destek": destek,
                "Direnç": direnc
            })

        st.session_state["tarama_df"] = pd.DataFrame(sonuclar).sort_values(by=["Skor", "Backtest (%)"], ascending=False)
        st.session_state["data_map"] = data_map
        st.session_state["sinyal_haritasi"] = sinyal_haritasi

# --- SEKMELİ PRO TERMİNAL ---
if "tarama_df" in st.session_state and not st.session_state["tarama_df"].empty:
    res_df = st.session_state["tarama_df"]
    data_map = st.session_state["data_map"]
    sinyal_haritasi = st.session_state["sinyal_haritasi"]

    tab1, tab2, tab3 = st.tabs(["🎯 Canlı Radar", "📊 Pro Grafik Terminali", "💰 Kasa & Lot Hesaplayıcı"])

    # SEKME 1: CANLI RADAR
    with tab1:
        f1, f2 = st.columns(2)
        min_skor = f1.slider("Minimum Güven Skoru Filtresi", 0.0, 10.0, 6.0, 0.5)
        sadece_yesil_macd = f2.checkbox("Sadece MACD Pozitif (🟢 Al) Olanları Göster", value=False)

        filt_df = res_df[res_df["Skor"] >= min_skor]
        if sadece_yesil_macd:
            filt_df = filt_df[filt_df["MACD"] == "🟢 Al"]

        st.dataframe(filt_df, use_container_width=True, hide_index=True)

    # SEKME 2: PRO GRAFİK TERMİNALİ
    with tab2:
        secilen = st.selectbox("İncelenecek Hisse:", res_df["Hisse"].tolist(), key="grafik_sec")
        df_full = data_map[secilen + ".IS"]
        df_plot = df_full.tail(100)
        row_info = res_df[res_df["Hisse"] == secilen].iloc[0]

        son_fiyat = df_plot["Close"].iloc[-1]
        son_atr = df_plot["ATR"].iloc[-1]
        sl_seviye = round(son_fiyat - (son_atr * atr_sl), 2)
        tp_seviye = round(son_fiyat + (son_atr * atr_tp), 2)

        # 3 Katmanlı Pro Grafik (Fiyat + Hacim + MACD/RSI)
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
            row_heights=[0.60, 0.20, 0.20]
        )

        # 1. Katman: Mumlar, EMA'lar ve Sinyal Okları
        fig.add_trace(go.Candlestick(
            x=df_plot.index, open=df_plot["Open"], high=df_plot["High"],
            low=df_plot["Low"], close=df_plot["Close"], name="Fiyat"
        ), row=1, col=1)

        fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["EMA20"], line=dict(color="#00E5FF", width=1.3), name="EMA 20"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["EMA50"], line=dict(color="#FF9100", width=1.8), name="EMA 50"), row=1, col=1)

        # Geçmiş AL Sinyallerini Grafiğe Ok Olarak Ekle
        sig_in_view = [d for d in sinyal_haritasi[secilen + ".IS"] if d in df_plot.index]
        if sig_in_view:
            fig.add_trace(go.Scatter(
                x=sig_in_view, y=df_plot.loc[sig_in_view, "Low"] * 0.985,
                mode="markers", marker=dict(symbol="triangle-up", size=12, color="#00E676"),
                name="Sniper AL Sinyali"
            ), row=1, col=1)

        # ATR Hedef / Stop ve Destek / Direnç
        fig.add_hline(y=tp_seviye, line_dash="dash", line_color="#00E676", annotation_text=f"ATR Hedef: {tp_seviye}", row=1, col=1)
        fig.add_hline(y=sl_seviye, line_dash="dash", line_color="#FF1744", annotation_text=f"ATR Stop: {sl_seviye}", row=1, col=1)
        fig.add_hline(y=row_info["Direnç"], line_dash="dot", line_color="#FFD600", annotation_text=f"Direnç: {row_info['Direnç']}", annotation_position="top left", row=1, col=1)
        fig.add_hline(y=row_info["Destek"], line_dash="dot", line_color="#29B6F6", annotation_text=f"Destek: {row_info['Destek']}", annotation_position="bottom left", row=1, col=1)

        # 2. Katman: Renkli Hacim
        vol_colors = ["#00E676" if c >= o else "#FF1744" for c, o in zip(df_plot["Close"], df_plot["Open"])]
        fig.add_trace(go.Bar(x=df_plot.index, y=df_plot["Volume"], marker_color=vol_colors, name="Hacim"), row=2, col=1)

        # 3. Katman: RSI 14
        fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["RSI"], line=dict(color="#D500F9", width=1.5), name="RSI 14"), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="gray", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="gray", row=3, col=1)

        fig.update_layout(template="plotly_dark", height=750, xaxis_rangeslider_visible=False, title=f"{secilen} ({zaman}) | Skor: {row_info['Skor']}/10 | Backtest: %{row_info['Backtest (%)']}")
        st.plotly_chart(fig, use_container_width=True)

    # SEKME 3: KASA & LOT HESAPLAYICI
    with tab3:
        st.subheader("💰 Profesyonel Pozisyon & Risk Yönetimi")
        hesap_hisse = st.selectbox("İşlem Planlanacak Hisse:", res_df["Hisse"].tolist(), key="risk_sec")
        df_r = data_map[hesap_hisse + ".IS"]
        giris = round(df_r["Close"].iloc[-1], 2)
        atr_val = df_r["ATR"].iloc[-1]
        stop = round(giris - (atr_val * atr_sl), 2)
        hedef = round(giris + (atr_val * atr_tp), 2)

        hisse_basi_risk = max(giris - stop, 0.01)
        maks_kayip_tl = kasa_tl * (risk_pct / 100)
        alinacak_lot = int(maks_kayip_tl / hisse_basi_risk)
        pozisyon_tutari = round(alinacak_lot * giris, 2)
        olasi_kar_tl = round(alinacak_lot * (hedef - giris), 2)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Giriş Fiyatı", f"{giris} TL")
        m2.metric("ATR Stop-Loss", f"{stop} TL", f"-{round((giris-stop)/giris*100, 1)}%")
        m3.metric("ATR Take-Profit", f"{hedef} TL", f"+{round((hedef-giris)/giris*100, 1)}%")
        m4.metric("Önerilen Lot Sayısı", f"{alinacak_lot} Adet")

        st.info(
            f"**İşlem Özeti ({hesap_hisse}):** Toplam **{pozisyon_tutari:,.2f} TL** tutarında alım yaparsan; "
            f"stop olursan kasanın tam **%{risk_pct}**'si (**-{maks_kayip_tl:,.2f} TL**) gider. "
            f"Hedefe ulaşırsan **+{olasi_kar_tl:,.2f} TL** kâr yazarsın."
        )
