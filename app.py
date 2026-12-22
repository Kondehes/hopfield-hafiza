import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="BIST Sniper Pro V4", page_icon="🎯", layout="wide")

# --- SANAL PORTFÖY HAFIZASI ---
if "pf_cash" not in st.session_state:
    st.session_state["pf_cash"] = 50000.0
if "pf_open" not in st.session_state:
    st.session_state["pf_open"] = []
if "pf_closed" not in st.session_state:
    st.session_state["pf_closed"] = []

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

# --- PRO V4 İNDİKATÖR MOTORU (EMA, RSI, MACD, ATR, ADX, MTF) ---
def process_dataframe(df, is_4h=False):
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.empty:
        return None, True

    # 4H modunda Günlük (1D) ana trend kontrolü (MTF)
    mtf_bullish = True
    if is_4h:
        df_1d = df.resample("1D").agg({"Close": "last"}).dropna()
        if len(df_1d) >= 50:
            ema50_1d = df_1d["Close"].ewm(span=50, adjust=False).mean().iloc[-1]
            mtf_bullish = bool(df_1d["Close"].iloc[-1] > ema50_1d)

        df = df.resample("4h").agg({
            "Open": "first", "High": "max", "Low": "min",
            "Close": "last", "Volume": "sum"
        }).dropna()

    if len(df) < 60:
        return None, mtf_bullish

    # EMA'lar
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    if not is_4h:
        mtf_bullish = bool(df["Close"].iloc[-1] > df["EMA50"].iloc[-1])

    # RSI 14
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Sig"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # ATR 14 & ADX 14 (Yatay Piyasa Kalkanı)
    high_low = df["High"] - df["Low"]
    high_close = np.abs(df["High"] - df["Close"].shift())
    low_close = np.abs(df["Low"] - df["Close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(window=14).mean()

    up_move = df["High"].diff()
    down_move = -df["Low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr_14 = tr.rolling(window=14).sum().replace(0, np.nan)
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(window=14).sum() / tr_14)
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(window=14).sum() / tr_14)
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)
    df["ADX"] = dx.rolling(window=14).mean()

    # Hacim Oranı
    df["VolMA20"] = df["Volume"].rolling(window=20).mean()
    df["VolRatio"] = df["Volume"] / df["VolMA20"].replace(0, np.nan)

    # Boşluksuz Grafik Tarihi
    fmt = "%d %b %H:%M" if is_4h else "%d %b %y"
    df["DateStr"] = df.index.strftime(fmt)
    return df, mtf_bullish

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

# --- GERÇEKÇİ BACKTEST (KOMİSYON + PROFIT FACTOR + İZ SÜREN STOP) ---
def run_v4_backtest(df, rsi_min, rsi_max, vol_mult, adx_min, atr_sl, atr_tp, use_trailing=True):
    signals = (
        (df["Close"] > df["EMA50"]) &
        (df["EMA20"] > df["EMA50"]) &
        (df["MACD"] > df["MACD_Sig"]) &
        (df["RSI"] >= rsi_min) & (df["RSI"] <= rsi_max) &
        (df["VolRatio"] >= vol_mult) &
        (df["ADX"] >= adx_min)
    )
    wins, losses = 0, 0
    gross_profit, gross_loss = 0.0, 0.0
    comm = 0.002  # %0.20 gidiş-dönüş BIST komisyon & kayma
    signal_dates = df.index[signals].tolist()

    for idx in signal_dates:
        pos = df.index.get_loc(idx)
        if pos + 1 >= len(df) or pd.isna(df["ATR"].iloc[pos]):
            continue
        entry = df["Close"].iloc[pos]
        atr = df["ATR"].iloc[pos]
        sl_price = entry - (atr * atr_sl)
        tp_price = entry + (atr * atr_tp)
        trail_trigger = entry + (atr * (atr_tp * 0.5))
        current_sl = sl_price

        for _, row in df.iloc[pos + 1 : pos + 25].iterrows():
            if use_trailing and row["High"] >= trail_trigger:
                current_sl = max(current_sl, entry * 1.003)  # Stopu maliyete çek

            if row["Low"] <= current_sl:
                ret = ((current_sl - entry) / entry) - comm
                if ret > 0:
                    wins += 1
                    gross_profit += ret
                else:
                    losses += 1
                    gross_loss += abs(ret)
                break
            if row["High"] >= tp_price:
                ret = ((tp_price - entry) / entry) - comm
                wins += 1
                gross_profit += ret
                break

    total = wins + losses
    win_rate = round((wins / total * 100), 1) if total > 0 else 0.0
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (round(gross_profit * 10, 2) if gross_profit > 0 else 0.0)
    return total, win_rate, profit_factor, signal_dates

# --- TOPLU VERİ ÇEKİCİ (1Y 4H / 2Y 1D) ---
@st.cache_data(ttl=900)
def batch_fetch(tickers_tuple, period, interval, is_4h):
    tickers = list(tickers_tuple)
    raw = yf.download(tickers, period=period, interval=interval, group_by="ticker", threads=True, progress=False)
    data_dict, mtf_dict = {}, {}

    if len(tickers) == 1:
        t = tickers[0]
        df_t = raw[t] if isinstance(raw.columns, pd.MultiIndex) and t in raw.columns.levels[0] else raw
        processed, mtf_ok = process_dataframe(df_t, is_4h=is_4h)
        if processed is not None:
            data_dict[t] = processed
            mtf_dict[t] = mtf_ok
    else:
        for t in tickers:
            try:
                if t in raw.columns.levels[0]:
                    processed, mtf_ok = process_dataframe(raw[t], is_4h=is_4h)
                    if processed is not None:
                        data_dict[t] = processed
                        mtf_dict[t] = mtf_ok
            except Exception:
                continue
    return data_dict, mtf_dict

# --- SOL KONTROL PANELİ ---
st.sidebar.title("🎛️ Sniper Pro V4")
liste_secim = st.sidebar.selectbox("Tarama Havuzu", ["BIST 30", "BIST 100 (Toplu)", "Özel Liste"])
if liste_secim == "Özel Liste":
    ozel = st.sidebar.text_input("Hisseler (virgülle)", "THYAO,MGROS,TCELL,AKBNK,DEVA")
    tickers = [x.strip().upper() + ".IS" for x in ozel.split(",") if x.strip()]
elif liste_secim == "BIST 30":
    tickers = BIST_30
else:
    tickers = BIST_100

zaman = st.sidebar.radio("Zaman Dilimi", ["Günlük (1D - 2 Yıl)", "4 Saatlik (4H - 1 Yıl)"])
is_4h = "4H" in zaman
interval = "1h" if is_4h else "1d"
period = "1y" if is_4h else "2y"

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Kurumsal Sinyal Filtreleri")
rsi_band = st.sidebar.slider("İdeal RSI Bandı", 20, 85, (45, 68))
vol_mult = st.sidebar.slider("Min. Hacim Çarpanı", 0.5, 3.0, 1.2, 0.1)
adx_min = st.sidebar.slider("Min. ADX Trend Gücü", 10, 40, 20, 1)
use_trailing = st.sidebar.checkbox("Backtest'te İz Süren Stop Aktif", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("🛡️ ATR Risk & Kasa Ayarı")
atr_sl = st.sidebar.number_input("Stop Çarpanı (x ATR)", 0.5, 4.0, 1.5, 0.1)
atr_tp = st.sidebar.number_input("Hedef Çarpanı (x ATR)", 1.0, 8.0, 3.0, 0.5)
kasa_tl = st.sidebar.number_input("Referans Kasa (TL)", 1000, 10000000, int(st.session_state["pf_cash"]), 5000)
risk_pct = st.sidebar.slider("İşlem Başı Maks. Risk (%)", 0.5, 5.0, 2.0, 0.5)

# --- ÜST BAR: XU100 ENDEKS KALKANI ---
st.title("🎯 BIST Sniper Pro Terminal V4")
xu_dict, _ = batch_fetch(("XU100.IS",), "6mo", "1d", False)
xu_20d_ret = 0.0
if "XU100.IS" in xu_dict:
    xu100 = xu_dict["XU100.IS"]
    son_xu, onceki_xu = xu100.iloc[-1], xu100.iloc[-2]
    xu_degisim = ((son_xu["Close"] - onceki_xu["Close"]) / onceki_xu["Close"]) * 100
    if len(xu100) >= 21:
        xu_20d_ret = ((son_xu["Close"] - xu100["Close"].iloc[-21]) / xu100["Close"].iloc[-21]) * 100
    durum = "🟢 GÜVENLİ (EMA50 Üstü)" if son_xu["Close"] > son_xu["EMA50"] else "🔴 RİSKLİ (EMA50 Altı)"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("BIST 100 (XU100)", f"{son_xu['Close']:,.0f}", f"{xu_degisim:.2f}%")
    c2.metric("Endeks RSI / ADX", f"{son_xu['RSI']:.1f} / {son_xu['ADX']:.1f}")
    c3.metric("Piyasa Kalkanı", durum)
    c4.metric("Sanal Portföy Nakit", f"{st.session_state['pf_cash']:,.0f} TL")

# --- TARAMA BUTONU ---
if st.button("🚀 Piyasayı Tara & Kurumsal Analiz Et", type="primary", use_container_width=True):
    with st.spinner(f"{len(tickers)} hisse taranıyor (ADX, RS, MTF ve Komisyonlu Backtest)..."):
        data_map, mtf_map = batch_fetch(tuple(tickers), period, interval, is_4h)
        sonuclar = []
        sinyal_haritasi = {}

        for t, df in data_map.items():
            son, onceki = df.iloc[-1], df.iloc[-2]
            degisim = ((son["Close"] - onceki["Close"]) / onceki["Close"]) * 100
            mtf_ok = mtf_map.get(t, True)

            # Endekse Göre Göreceli Güç (Son 20 Mum)
            hisse_20_ret = ((son["Close"] - df["Close"].iloc[-21]) / df["Close"].iloc[-21]) * 100 if len(df) >= 21 else 0.0
            rs_diff = round(hisse_20_ret - xu_20d_ret, 1)

            # 10 üzerinden V4 Kurumsal Güven Skoru
            skor = 0.0
            if son["Close"] > son["EMA50"]: skor += 2.0
            if son["EMA20"] > son["EMA50"]: skor += 1.0
            if son["MACD"] > son["MACD_Sig"]: skor += 1.5
            if rsi_band[0] <= son["RSI"] <= rsi_band[1]: skor += 1.5
            if son["VolRatio"] >= vol_mult: skor += 1.5
            if son["ADX"] >= adx_min: skor += 1.0
            if rs_diff > 0: skor += 0.5
            if mtf_ok: skor += 1.0

            islem_sayisi, win_rate, pf, sig_dates = run_v4_backtest(
                df, rsi_band[0], rsi_band[1], vol_mult, adx_min, atr_sl, atr_tp, use_trailing
            )
            destek, direnc = find_support_resistance(df)
            sinyal_haritasi[t] = sig_dates

            sonuclar.append({
                "Hisse": t.replace(".IS", ""),
                "Fiyat": round(son["Close"], 2),
                "Değişim (%)": round(degisim, 2),
                "Skor": round(skor, 1),
                "Profit Factor": pf,
                "Backtest (%)": win_rate,
                "Test": islem_sayisi,
                "ADX": round(son["ADX"], 1),
                "RS (vs XU100)": rs_diff,
                "1D Onay": "✅" if mtf_ok else "❌",
                "RSI": round(son["RSI"], 1),
                "Destek": destek,
                "Direnç": direnc
            })

        st.session_state["tarama_df"] = pd.DataFrame(sonuclar).sort_values(by=["Skor", "Profit Factor"], ascending=False)
        st.session_state["data_map"] = data_map
        st.session_state["sinyal_haritasi"] = sinyal_haritasi

# --- 4 SEKMELİ PRO TERMİNAL ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Canlı Radar", "📊 Pro Grafik Terminali", "💰 Kasa & Lot Hesaplayıcı", "💼 Sanal Test Portföyü"
])

if "tarama_df" in st.session_state and not st.session_state["tarama_df"].empty:
    res_df = st.session_state["tarama_df"]
    data_map = st.session_state["data_map"]
    sinyal_haritasi = st.session_state["sinyal_haritasi"]

    # SEKME 1: CANLI RADAR
    with tab1:
        f1, f2, f3 = st.columns(3)
        min_skor = f1.slider("Minimum Güven Skoru", 0.0, 10.0, 6.5, 0.5)
        sadece_mtf = f2.checkbox("Sadece Günlük (1D) Onaylılar ✅", value=True)
        sadece_lider = f3.checkbox("Sadece Endeksten Güçlüler (RS > 0)", value=False)

        filt_df = res_df[res_df["Skor"] >= min_skor]
        if sadece_mtf:
            filt_df = filt_df[filt_df["1D Onay"] == "✅"]
        if sadece_lider:
            filt_df = filt_df[filt_df["RS (vs XU100)"] > 0]

        st.dataframe(filt_df, use_container_width=True, hide_index=True)

    # SEKME 2: PRO GRAFİK TERMİNALİ
    with tab2:
        g1, g2 = st.columns([2, 2])
        with g1:
            secilen = st.selectbox("İncelenecek Hisse:", res_df["Hisse"].tolist(), key="grafik_sec")
        with g2:
            mum_secim = st.radio("Yakınlaştırma (Mum):", [40, 80, 150, 250, 500], index=2, horizontal=True)

        k1, k2, k3, k4 = st.columns(4)
        show_ema = k1.checkbox("EMA 20 / 50", value=True)
        show_sr = k2.checkbox("Destek / Direnç", value=True)
        show_atr = k3.checkbox("ATR Hedef / Stop", value=True)
        show_sig = k4.checkbox("Sinyal Okları (▲)", value=True)

        df_full = data_map[secilen + ".IS"]
        df_plot = df_full.tail(mum_secim)
        row_info = res_df[res_df["Hisse"] == secilen].iloc[0]

        son_fiyat = df_plot["Close"].iloc[-1]
        son_atr = df_plot["ATR"].iloc[-1]
        sl_seviye = round(son_fiyat - (son_atr * atr_sl), 2)
        tp_seviye = round(son_fiyat + (son_atr * atr_tp), 2)

        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.62, 0.19, 0.19])

        fig.add_trace(go.Candlestick(
            x=df_plot["DateStr"], open=df_plot["Open"], high=df_plot["High"],
            low=df_plot["Low"], close=df_plot["Close"], name="Fiyat",
            increasing_line_color="#00E676", decreasing_line_color="#FF1744"
        ), row=1, col=1)

        if show_ema:
            fig.add_trace(go.Scatter(x=df_plot["DateStr"], y=df_plot["EMA20"], line=dict(color="#00E5FF", width=1.4), name="EMA 20"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_plot["DateStr"], y=df_plot["EMA50"], line=dict(color="#FF9100", width=1.8), name="EMA 50"), row=1, col=1)

        if show_sig:
            sig_in_view = [d for d in sinyal_haritasi[secilen + ".IS"] if d in df_plot.index]
            if sig_in_view:
                fig.add_trace(go.Scatter(
                    x=df_plot.loc[sig_in_view, "DateStr"],
                    y=df_plot.loc[sig_in_view, "Low"] * 0.985,
                    mode="markers", marker=dict(symbol="triangle-up", size=12, color="#00E676"),
                    name="Sniper AL"
                ), row=1, col=1)

        if show_atr:
            fig.add_hline(y=tp_seviye, line_dash="dash", line_color="#00E676", annotation_text=f"Hedef: {tp_seviye}", row=1, col=1)
            fig.add_hline(y=sl_seviye, line_dash="dash", line_color="#FF1744", annotation_text=f"Stop: {sl_seviye}", row=1, col=1)

        if show_sr:
            fig.add_hline(y=row_info["Direnç"], line_dash="dot", line_color="#FFD600", annotation_text=f"Direnç: {row_info['Direnç']}", annotation_position="top left", row=1, col=1)
            fig.add_hline(y=row_info["Destek"], line_dash="dot", line_color="#29B6F6", annotation_text=f"Destek: {row_info['Destek']}", annotation_position="bottom left", row=1, col=1)

        vol_colors = ["#00E676" if c >= o else "#FF1744" for c, o in zip(df_plot["Close"], df_plot["Open"])]
        fig.add_trace(go.Bar(x=df_plot["DateStr"], y=df_plot["Volume"], marker_color=vol_colors, name="Hacim"), row=2, col=1)

        fig.add_trace(go.Scatter(x=df_plot["DateStr"], y=df_plot["RSI"], line=dict(color="#D500F9", width=1.5), name="RSI 14"), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="gray", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="gray", row=3, col=1)

        fig.update_layout(
            template="plotly_dark", height=700, dragmode="pan", hovermode="x unified",
            xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
            title=f"{secilen} | Skor: {row_info['Skor']}/10 | PF: {row_info['Profit Factor']} | ADX: {row_info['ADX']}"
        )
        fig.update_xaxes(type="category", nticks=8)
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})

    # SEKME 3: KASA & LOT HESAPLAYICI + TEK TIKLA SANAL ALIM
    with tab3:
        st.subheader("💰 Pozisyon Planlama & Sanal Alım")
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
        m4.metric("Önerilen Lot", f"{alinacak_lot} Adet")

        st.info(f"**Özet ({hesap_hisse}):** Tutar: **{pozisyon_tutari:,.2f} TL** | Stop Riski: **-{maks_kayip_tl:,.2f} TL** | Hedef Kâr: **+{olasi_kar_tl:,.2f} TL**")

        if st.button(f"📥 {hesap_hisse} ({alinacak_lot} Lot) Sanal Portföye AL", type="primary"):
            maliyet = pozisyon_tutari * 1.001  # %0.1 alış komisyonu
            if alinacak_lot <= 0:
                st.error("Lot sayısı 0 olamaz.")
            elif maliyet > st.session_state["pf_cash"]:
                st.error(f"Yetersiz Sanal Nakit! Mevcut Nakit: {st.session_state['pf_cash']:,.2f} TL")
            else:
                st.session_state["pf_cash"] -= maliyet
                st.session_state["pf_open"].append({
                    "Hisse": hesap_hisse,
                    "Tarih": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Lot": alinacak_lot,
                    "Alis": giris,
                    "Stop": stop,
                    "Hedef": hedef
                })
                st.success(f"{hesap_hisse} sanal portföye eklendi! 'Sanal Test Portföyü' sekmesinden takip edebilirsin. 🚀")
else:
    with tab1:
        st.info("Taramayı başlatmak için yukarıdaki **'🚀 Piyasayı Tara & Kurumsal Analiz Et'** butonuna bas Şef.")
    with tab2:
        st.info("Önce tarama yapmalısın.")
    with tab3:
        st.info("Önce tarama yapmalısın.")

# SEKME 4: SANAL TEST PORTFÖYÜ (PAPER TRADING)
with tab4:
    st.subheader("💼 Sanal Test Portföyü (Paper Trading)")

    # Canlı Değer Hesaplama
    acik_deger = 0.0
    guncel_tablo = []
    for idx, pos in enumerate(st.session_state["pf_open"]):
        ticker_key = pos["Hisse"] + ".IS"
        # Eğer tarama hafızasındaysa oradan, yoksa anlık çek
        if "data_map" in st.session_state and ticker_key in st.session_state["data_map"]:
            guncel_fiyat = round(st.session_state["data_map"][ticker_key]["Close"].iloc[-1], 2)
        else:
            d_tmp = yf.download(ticker_key, period="5d", interval="1d", progress=False)
            guncel_fiyat = round(float(d_tmp["Close"].iloc[-1]), 2) if not d_tmp.empty else pos["Alis"]

        tutar = guncel_fiyat * pos["Lot"]
        acik_deger += tutar
        kz_tl = round((guncel_fiyat - pos["Alis"]) * pos["Lot"], 2)
        kz_pct = round(((guncel_fiyat - pos["Alis"]) / pos["Alis"]) * 100, 2)

        durum_etiket = "⏳ Açık"
        if guncel_fiyat >= pos["Hedef"]: durum_etiket = "🎯 HEDEFE ULAŞTI!"
        elif guncel_fiyat <= pos["Stop"]: durum_etiket = "🛑 STOP OLDU!"

        guncel_tablo.append({
            "ID": idx, "Hisse": pos["Hisse"], "Lot": pos["Lot"],
            "Alış": pos["Alis"], "Güncel": guncel_fiyat,
            "Stop": pos["Stop"], "Hedef": pos["Hedef"],
            "K/Z (TL)": kz_tl, "K/Z (%)": kz_pct, "Durum": durum_etiket
        })

    toplam_varlik = st.session_state["pf_cash"] + acik_deger
    p1, p2, p3 = st.columns(3)
    p1.metric("Toplam Portföy Değeri", f"{toplam_varlik:,.2f} TL")
    p2.metric("Kullanılabilir Nakit", f"{st.session_state['pf_cash']:,.2f} TL")
    p3.metric("Açık Pozisyon Değeri", f"{acik_deger:,.2f} TL")

    st.markdown("### 📌 Açık Pozisyonlar")
    if guncel_tablo:
        st.dataframe(pd.DataFrame(guncel_tablo).drop(columns=["ID"]), use_container_width=True, hide_index=True)
        kapat_sec = st.selectbox("Kapatmak İstediğin Pozisyon:", [f"{r['ID']} - {r['Hisse']} ({r['Lot']} Lot)" for r in guncel_tablo])
        if st.button("🔴 Seçili Pozisyonu Güncel Fiyattan Kapat"):
            k_id = int(kapat_sec.split(" - ")[0])
            row_k = guncel_tablo[k_id]
            satis_geliri = (row_k["Güncel"] * row_k["Lot"]) * 0.999  # %0.1 satış komisyonu
            st.session_state["pf_cash"] += satis_geliri
            kapanan = st.session_state["pf_open"].pop(k_id)
            kapanan["Satis"] = row_k["Güncel"]
            kapanan["Net K/Z (TL)"] = row_k["K/Z (TL)"]
            kapanan["Net K/Z (%)"] = row_k["K/Z (%)"]
            kapanan["Kapanis_Tarihi"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            st.session_state["pf_closed"].append(kapanan)
            st.success(f"{row_k['Hisse']} kapatıldı! Nakit güncellendi.")
            st.rerun()
    else:
        st.info("Henüz açık sanal pozisyon yok. 'Kasa & Lot Hesaplayıcı' sekmesinden tek tıkla alım yapabilirsin.")

    if st.session_state["pf_closed"]:
        st.markdown("### 📜 Kapanan İşlem Geçmişi")
        st.dataframe(pd.DataFrame(st.session_state["pf_closed"]), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 💾 Portföy Yedekleme (Uyku Modu Koruması)")
    b1, b2 = st.columns(2)
    yedek_data = json.dumps({
        "pf_cash": st.session_state["pf_cash"],
        "pf_open": st.session_state["pf_open"],
        "pf_closed": st.session_state["pf_closed"]
    }, ensure_ascii=False, indent=2)
    b1.download_button("⬇️ Portföyü Yedekle (JSON)", yedek_data, file_name="bist_sanal_portfoy.json", mime="application/json")

    yuklenen = b2.file_uploader("⬆️ Yedekten Geri Yükle (JSON)", type=["json"])
    if yuklenen is not None:
        loaded = json.load(yuklenen)
        st.session_state["pf_cash"] = loaded.get("pf_cash", 50000.0)
        st.session_state["pf_open"] = loaded.get("pf_open", [])
        st.session_state["pf_closed"] = loaded.get("pf_closed", [])
        st.success("Portföy yedekten yüklendi! 🚀")
