import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="BIST & Kripto Sniper V5.1", page_icon="🎯", layout="wide")

# --- SANAL PORTFÖY HAFIZASI (GÜVENLİ BAŞLATMA) ---
if "portfolios" not in st.session_state or not isinstance(st.session_state["portfolios"], dict):
    st.session_state["portfolios"] = {}

if "BIST" not in st.session_state["portfolios"]:
    st.session_state["portfolios"]["BIST"] = {"cash": 50000.0, "open": [], "closed": []}

if "KRIPTO" not in st.session_state["portfolios"]:
    st.session_state["portfolios"]["KRIPTO"] = {"cash": 2000.0, "open": [], "closed": []}

# --- VARLIK LİSTELERİ ---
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

KRIPTO_TOP = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD",
    "DOGE-USD", "AVAX-USD", "LINK-USD", "DOT-USD", "TRX-USD", "TON11419-USD",
    "SUI20947-USD", "NEAR-USD", "APT21794-USD", "UNI7083-USD", "LTC-USD",
    "ATOM-USD", "ARB11841-USD", "OP-USD", "INJ-USD", "FET-USD", "RNDR-USD",
    "AAVE-USD", "FIL-USD", "ALGO-USD", "VET-USD", "SAND-USD", "MANA-USD", "PEPE24478-USD"
]

def rnd_price(val):
    val = float(val)
    if val < 0.01: return round(val, 6)
    if val < 1.0: return round(val, 4)
    return round(val, 2)

def clean_symbol(ticker):
    return ticker.replace(".IS", "").split("-")[0]

# --- PRO İNDİKATÖR MOTORU ---
def process_dataframe(df, is_4h=False):
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.empty:
        return None, True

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

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    if not is_4h:
        mtf_bullish = bool(df["Close"].iloc[-1] > df["EMA50"].iloc[-1])

    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Sig"] = df["MACD"].ewm(span=9, adjust=False).mean()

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

    df["VolMA20"] = df["Volume"].rolling(window=20).mean()
    df["VolRatio"] = df["Volume"] / df["VolMA20"].replace(0, np.nan)

    fmt = "%d %b %H:%M" if is_4h else "%d %b %y"
    df["DateStr"] = df.index.strftime(fmt)
    return df, mtf_bullish

def find_support_resistance(df, lookback=80):
    sub = df.tail(lookback)
    son_fiyat = sub["Close"].iloc[-1]
    highs, lows = sub["High"], sub["Low"]

    piv_highs = highs[(highs == highs.rolling(5, center=True).max())].dropna().values
    piv_lows = lows[(lows == lows.rolling(5, center=True).min())].dropna().values

    direncler = sorted([p for p in piv_highs if p > son_fiyat * 1.005])
    destekler = sorted([p for p in piv_lows if p < son_fiyat * 0.995], reverse=True)

    return (
        rnd_price(destekler[0]) if destekler else rnd_price(sub["Low"].min()),
        rnd_price(direncler[0]) if direncler else rnd_price(sub["High"].max())
    )

def run_v5_backtest(df, rsi_min, rsi_max, vol_mult, adx_min, atr_sl, atr_tp, use_trailing=True):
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
    comm = 0.002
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
                current_sl = max(current_sl, entry * 1.003)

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
st.sidebar.title("🎛️ Sniper Pro V5.1")
piyasa_sec = st.sidebar.radio("🌐 Piyasa Seçimi", ["🇹🇷 BIST (Hisse)", "🪙 Kripto (USD)"], horizontal=True)
is_crypto = "Kripto" in piyasa_sec
market_key = "KRIPTO" if is_crypto else "BIST"
curr = "$" if is_crypto else "TL"
bench_ticker = "BTC-USD" if is_crypto else "XU100.IS"
bench_name = "Bitcoin (BTC)" if is_crypto else "BIST 100 (XU100)"

if is_crypto:
    liste_secim = st.sidebar.selectbox("Tarama Havuzu", ["Top 30 Kripto", "Özel Coin Listesi"])
    if liste_secim == "Özel Coin Listesi":
        ozel = st.sidebar.text_input("Coinler (virgülle, örn: BTC,ETH,SOL,AVAX)", "BTC,ETH,SOL,AVAX,XRP,DOGE")
        tickers = [x.strip().upper() + "-USD" for x in ozel.split(",") if x.strip()]
    else:
        tickers = KRIPTO_TOP
else:
    liste_secim = st.sidebar.selectbox("Tarama Havuzu", ["BIST 30", "BIST 100 (Toplu)", "Özel Hisse Listesi"])
    if liste_secim == "Özel Hisse Listesi":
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
st.sidebar.subheader(f"🛡️ ATR Risk & Kasa ({curr})")
atr_sl = st.sidebar.number_input("Stop Çarpanı (x ATR)", 0.5, 4.0, 1.5, 0.1)
atr_tp = st.sidebar.number_input("Hedef Çarpanı (x ATR)", 1.0, 8.0, 3.0, 0.5)
pf_aktif = st.session_state["portfolios"][market_key]
kasa_val = st.sidebar.number_input(f"Referans Kasa ({curr})", 100, 10000000, max(100, int(pf_aktif["cash"])), 500)
risk_pct = st.sidebar.slider("İşlem Başı Maks. Risk (%)", 0.5, 5.0, 2.0, 0.5)

# --- ÜST BAR: PİYASA KALKANI (XU100 veya BTC) ---
st.title(f"🎯 {'Kripto' if is_crypto else 'BIST'} Sniper Pro Terminal V5.1")
bench_dict, _ = batch_fetch((bench_ticker,), "6mo", "1d", False)
bench_20d_ret = 0.0
if bench_ticker in bench_dict:
    bdf = bench_dict[bench_ticker]
    son_b, onceki_b = bdf.iloc[-1], bdf.iloc[-2]
    b_degisim = ((son_b["Close"] - onceki_b["Close"]) / onceki_b["Close"]) * 100
    if len(bdf) >= 21:
        bench_20d_ret = ((son_b["Close"] - bdf["Close"].iloc[-21]) / bdf["Close"].iloc[-21]) * 100
    durum = "🟢 GÜVENLİ (EMA50 Üstü)" if son_b["Close"] > son_b["EMA50"] else "🔴 RİSKLİ (EMA50 Altı)"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(bench_name, f"{son_b['Close']:,.2f} {curr}", f"{b_degisim:.2f}%")
    c2.metric("Kalkan RSI / ADX", f"{son_b['RSI']:.1f} / {son_b['ADX']:.1f}")
    c3.metric("Piyasa Kalkanı", durum)
    c4.metric(f"Sanal Nakit ({market_key})", f"{pf_aktif['cash']:,.2f} {curr}")

# --- TARAMA BUTONU ---
if st.button(f"🚀 {market_key} Piyasasını Tara & Analiz Et", type="primary", use_container_width=True):
    with st.spinner(f"{len(tickers)} varlık taranıyor (ADX, RS, MTF ve Komisyonlu Backtest)..."):
        data_map, mtf_map = batch_fetch(tuple(tickers), period, interval, is_4h)
        sonuclar = []
        sinyal_haritasi = {}
        ticker_lookup = {}

        for t, df in data_map.items():
            son, onceki = df.iloc[-1], df.iloc[-2]
            degisim = ((son["Close"] - onceki["Close"]) / onceki["Close"]) * 100
            mtf_ok = mtf_map.get(t, True)

            varlik_20_ret = ((son["Close"] - df["Close"].iloc[-21]) / df["Close"].iloc[-21]) * 100 if len(df) >= 21 else 0.0
            rs_diff = round(varlik_20_ret - bench_20d_ret, 1)

            skor = 0.0
            if son["Close"] > son["EMA50"]: skor += 2.0
            if son["EMA20"] > son["EMA50"]: skor += 1.0
            if son["MACD"] > son["MACD_Sig"]: skor += 1.5
            if rsi_band[0] <= son["RSI"] <= rsi_band[1]: skor += 1.5
            if son["VolRatio"] >= vol_mult: skor += 1.5
            if son["ADX"] >= adx_min: skor += 1.0
            if rs_diff > 0: skor += 0.5
            if mtf_ok: skor += 1.0

            islem_sayisi, win_rate, pf, sig_dates = run_v5_backtest(
                df, rsi_band[0], rsi_band[1], vol_mult, adx_min, atr_sl, atr_tp, use_trailing
            )
            destek, direnc = find_support_resistance(df)
            sym = clean_symbol(t)
            sinyal_haritasi[sym] = sig_dates
            ticker_lookup[sym] = t

            sonuclar.append({
                "Varlık": sym,
                f"Fiyat ({curr})": rnd_price(son["Close"]),
                "Değişim (%)": round(degisim, 2),
                "Skor": round(skor, 1),
                "Profit Factor": pf,
                "Backtest (%)": win_rate,
                "Test": islem_sayisi,
                "ADX": round(son["ADX"], 1),
                f"RS (vs {'BTC' if is_crypto else 'XU100'})": rs_diff,
                "1D Onay": "✅" if mtf_ok else "❌",
                "RSI": round(son["RSI"], 1),
                "Destek": destek,
                "Direnç": direnc
            })

        st.session_state[f"tarama_{market_key}"] = pd.DataFrame(sonuclar).sort_values(by=["Skor", "Profit Factor"], ascending=False)
        st.session_state[f"datamap_{market_key}"] = data_map
        st.session_state[f"sinyal_{market_key}"] = sinyal_haritasi
        st.session_state[f"lookup_{market_key}"] = ticker_lookup

# --- 4 SEKMELİ PRO TERMİNAL ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Canlı Radar", "📊 Pro Grafik Terminali", "💰 Kasa & Pozisyon", f"💼 Sanal Portföy ({market_key})"
])

has_data = f"tarama_{market_key}" in st.session_state and not st.session_state[f"tarama_{market_key}"].empty

if has_data:
    res_df = st.session_state[f"tarama_{market_key}"]
    data_map = st.session_state[f"datamap_{market_key}"]
    sinyal_haritasi = st.session_state[f"sinyal_{market_key}"]
    ticker_lookup = st.session_state[f"lookup_{market_key}"]
    rs_col = f"RS (vs {'BTC' if is_crypto else 'XU100'})"

    # SEKME 1: CANLI RADAR
    with tab1:
        f1, f2, f3 = st.columns(3)
        min_skor = f1.slider("Minimum Güven Skoru", 0.0, 10.0, 6.0, 0.5)
        sadece_mtf = f2.checkbox("Sadece Günlük (1D) Onaylılar ✅", value=False)
        sadece_lider = f3.checkbox(f"Sadece {'BTC' if is_crypto else 'Endeks'}'ten Güçlüler (RS > 0)", value=False)

        filt_df = res_df[res_df["Skor"] >= min_skor]
        if sadece_mtf:
            filt_df = filt_df[filt_df["1D Onay"] == "✅"]
        if sadece_lider:
            filt_df = filt_df[filt_df[rs_col] > 0]

        st.dataframe(filt_df, use_container_width=True, hide_index=True)

    # SEKME 2: PRO GRAFİK TERMİNALİ
    with tab2:
        g1, g2 = st.columns([2, 2])
        with g1:
            secilen = st.selectbox("İncelenecek Varlık:", res_df["Varlık"].tolist(), key=f"grafik_{market_key}")
        with g2:
            mum_secim = st.radio("Yakınlaştırma (Mum):", [40, 80, 150, 250, 500], index=2, horizontal=True)

        k1, k2, k3, k4 = st.columns(4)
        show_ema = k1.checkbox("EMA 20 / 50", value=True)
        show_sr = k2.checkbox("Destek / Direnç", value=True)
        show_atr = k3.checkbox("ATR Hedef / Stop", value=True)
        show_sig = k4.checkbox("Sinyal Okları (▲)", value=True)

        t_full = ticker_lookup[secilen]
        df_plot = data_map[t_full].tail(mum_secim)
        row_info = res_df[res_df["Varlık"] == secilen].iloc[0]

        son_fiyat = df_plot["Close"].iloc[-1]
        son_atr = df_plot["ATR"].iloc[-1]
        sl_seviye = rnd_price(son_fiyat - (son_atr * atr_sl))
        tp_seviye = rnd_price(son_fiyat + (son_atr * atr_tp))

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
            sig_in_view = [d for d in sinyal_haritasi[secilen] if d in df_plot.index]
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
            title=f"{secilen} ({curr}) | Skor: {row_info['Skor']}/10 | PF: {row_info['Profit Factor']} | ADX: {row_info['ADX']}"
        )
        fig.update_xaxes(type="category", nticks=8)
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})

    # SEKME 3: KASA & POZİSYON HESAPLAYICI
    with tab3:
        st.subheader(f"💰 Pozisyon Planlama & Sanal Alım ({curr})")
        hesap_varlik = st.selectbox("İşlem Planlanacak Varlık:", res_df["Varlık"].tolist(), key=f"risk_{market_key}")
        t_r = ticker_lookup[hesap_varlik]
        df_r = data_map[t_r]
        giris = rnd_price(df_r["Close"].iloc[-1])
        atr_val = df_r["ATR"].iloc[-1]
        stop = rnd_price(giris - (atr_val * atr_sl))
        hedef = rnd_price(giris + (atr_val * atr_tp))

        birim_risk = max(giris - stop, 1e-6)
        maks_kayip = kasa_val * (risk_pct / 100)
        miktar = round(maks_kayip / birim_risk, 4) if is_crypto else int(maks_kayip / birim_risk)
        poz_tutari = round(miktar * giris, 2)
        olasi_kar = round(miktar * (hedef - giris), 2)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Giriş Fiyatı", f"{giris} {curr}")
        m2.metric("ATR Stop-Loss", f"{stop} {curr}", f"-{round((giris-stop)/giris*100, 1)}%")
        m3.metric("ATR Take-Profit", f"{hedef} {curr}", f"+{round((hedef-giris)/giris*100, 1)}%")
        m4.metric("Önerilen Miktar", f"{miktar} {'Adet' if is_crypto else 'Lot'}")

        st.info(f"**Özet ({hesap_varlik}):** Tutar: **{poz_tutari:,.2f} {curr}** | Stop Riski: **-{maks_kayip:,.2f} {curr}** | Hedef Kâr: **+{olasi_kar:,.2f} {curr}**")

        if st.button(f"📥 {hesap_varlik} ({miktar}) Sanal Portföye AL", type="primary"):
            maliyet = poz_tutari * 1.001
            if miktar <= 0:
                st.error("Miktar 0 olamaz.")
            elif maliyet > pf_aktif["cash"]:
                st.error(f"Yetersiz Sanal Nakit! Mevcut: {pf_aktif['cash']:,.2f} {curr}")
            else:
                pf_aktif["cash"] -= maliyet
                pf_aktif["open"].append({
                    "Varlık": hesap_varlik, "Ticker": t_r,
                    "Tarih": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Miktar": miktar, "Alis": giris, "Stop": stop, "Hedef": hedef
                })
                st.success(f"{hesap_varlik} {market_key} sanal portföyüne eklendi! 🚀")
else:
    with tab1:
        st.info(f"Taramayı başlatmak için yukarıdaki **'🚀 {market_key} Piyasasını Tara & Analiz Et'** butonuna bas Şef.")
    with tab2:
        st.info("Önce tarama yapmalısın.")
    with tab3:
        st.info("Önce tarama yapmalısın.")

# SEKME 4: SANAL TEST PORTFÖYÜ
with tab4:
    st.subheader(f"💼 Sanal Test Portföyü — {market_key} ({curr})")

    acik_deger = 0.0
    guncel_tablo = []
    for idx, pos in enumerate(pf_aktif["open"]):
        t_key = pos["Ticker"]
        if has_data and t_key in st.session_state[f"datamap_{market_key}"]:
            guncel_fiyat = rnd_price(st.session_state[f"datamap_{market_key}"][t_key]["Close"].iloc[-1])
        else:
            d_tmp = yf.download(t_key, period="5d", interval="1d", progress=False)
            guncel_fiyat = rnd_price(d_tmp["Close"].iloc[-1]) if not d_tmp.empty else pos["Alis"]

        tutar = guncel_fiyat * pos["Miktar"]
        acik_deger += tutar
        kz_tutar = round((guncel_fiyat - pos["Alis"]) * pos["Miktar"], 2)
        kz_pct = round(((guncel_fiyat - pos["Alis"]) / pos["Alis"]) * 100, 2)

        durum_etiket = "⏳ Açık"
        if guncel_fiyat >= pos["Hedef"]: durum_etiket = "🎯 HEDEFE ULAŞTI!"
        elif guncel_fiyat <= pos["Stop"]: durum_etiket = "🛑 STOP OLDU!"

        guncel_tablo.append({
            "ID": idx, "Varlık": pos["Varlık"], "Miktar": pos["Miktar"],
            "Alış": pos["Alis"], "Güncel": guncel_fiyat,
            "Stop": pos["Stop"], "Hedef": pos["Hedef"],
            f"K/Z ({curr})": kz_tutar, "K/Z (%)": kz_pct, "Durum": durum_etiket
        })

    toplam_varlik = pf_aktif["cash"] + acik_deger
    p1, p2, p3 = st.columns(3)
    p1.metric("Toplam Portföy", f"{toplam_varlik:,.2f} {curr}")
    p2.metric("Kullanılabilir Nakit", f"{pf_aktif['cash']:,.2f} {curr}")
    p3.metric("Açık Pozisyonlar", f"{acik_deger:,.2f} {curr}")

    st.markdown("### 📌 Açık Pozisyonlar")
    if guncel_tablo:
        st.dataframe(pd.DataFrame(guncel_tablo).drop(columns=["ID"]), use_container_width=True, hide_index=True)
        kapat_sec = st.selectbox("Kapatmak İstediğin Pozisyon:", [f"{r['ID']} - {r['Varlık']} ({r['Miktar']})" for r in guncel_tablo])
        if st.button("🔴 Seçili Pozisyonu Güncel Fiyattan Kapat"):
            k_id = int(kapat_sec.split(" - ")[0])
            row_k = guncel_tablo[k_id]
            satis_geliri = (row_k["Güncel"] * row_k["Miktar"]) * 0.999
            pf_aktif["cash"] += satis_geliri
            kapanan = pf_aktif["open"].pop(k_id)
            kapanan["Satis"] = row_k["Güncel"]
            kapanan[f"Net K/Z ({curr})"] = row_k[f"K/Z ({curr})"]
            kapanan["Net K/Z (%)"] = row_k["K/Z (%)"]
            kapanan["Kapanis_Tarihi"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            pf_aktif["closed"].append(kapanan)
            st.success(f"{row_k['Varlık']} kapatıldı!")
            st.rerun()
    else:
        st.info(f"Henüz açık {market_key} pozisyonu yok.")

    if pf_aktif["closed"]:
        st.markdown("### 📜 Kapanan İşlem Geçmişi")
        st.dataframe(pd.DataFrame(pf_aktif["closed"]), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 💾 Tüm Portföyleri Yedekle (BIST + Kripto)")
    b1, b2 = st.columns(2)
    yedek_data = json.dumps(st.session_state["portfolios"], ensure_ascii=False, indent=2)
    b1.download_button("⬇️ Portföyü Yedekle (JSON)", yedek_data, file_name="sniper_v5_portfoy.json", mime="application/json")

    yuklenen = b2.file_uploader("⬆️ Yedekten Geri Yükle (JSON)", type=["json"])
        if yuklenen is not None:
        try:
            loaded = json.load(yuklenen)
            if isinstance(loaded, dict) and "BIST" in loaded and "KRIPTO" in loaded:
                st.session_state["portfolios"] = loaded
                st.success("V5 Portföyü (BIST + Kripto) yüklendi! 🚀")
                st.rerun()
            elif isinstance(loaded, dict) and "pf_cash" in loaded:
                yeni_acik = []
                for p in loaded.get("pf_open", []):
                    hisse = p.get("Hisse", p.get("Varlık", ""))
                    yeni_acik.append({
                        "Varlık": hisse,
                        "Ticker": p.get("Ticker", f"{hisse}.IS"),
                        "Tarih": p.get("Tarih", ""),
                        "Miktar": p.get("Lot", p.get("Miktar", 0)),
                        "Alis": p.get("Alis", 0.0),
                        "Stop": p.get("Stop", 0.0),
                        "Hedef": p.get("Hedef", 0.0)
                    })
                st.session_state["portfolios"]["BIST"] = {
                    "cash": float(loaded.get("pf_cash", 50000.0)),
                    "open": yeni_acik,
                    "closed": loaded.get("pf_closed", [])
                }
                st.success("Eski V4 dosyan V5'e çevrilip BIST portföyüne yüklendi! 🎯")
                st.rerun()
            else:
                st.warning("Bu dosya tanınmayan bir formatta.")
        except Exception as e:
            st.error(f"Dosya okunamadı: {e}")

