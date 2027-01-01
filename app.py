import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 페이지 설정
st.set_page_config(page_title="실전 주식 분석 대시보드", layout="wide")
st.title("📈 실전 주식 분석 & 컨플루언스 대시보드")

# ==========================================
# 사이드바 설정
# ==========================================
st.sidebar.header("⚙️ 기본 설정")
ticker = st.sidebar.text_input("종목 티커 (예: MU, NVDA, AAPL)", value="MU").upper()
period = st.sidebar.selectbox("조회 기간", ["6mo", "1y", "2y", "5y"], index=1)

st.sidebar.markdown("---")
st.sidebar.header("📐 피보나치 설정")
fib_lookback = st.sidebar.slider("고점/저점 탐색 기간 (거래일)", min_value=20, max_value=250, value=120, step=10)

st.sidebar.markdown("---")
st.sidebar.header("💼 내 포지션 & 물타기 시뮬레이터")
my_avg_price = st.sidebar.number_input("현재 평단가 ($)", value=780.0, step=1.0)
my_shares = st.sidebar.number_input("현재 보유 수량 (주)", value=5, step=1, min_value=0)
add_price = st.sidebar.number_input("추가 매수 예상가 ($)", value=700.0, step=1.0)
add_shares = st.sidebar.number_input("추가 매수 수량 (주)", value=0, step=1, min_value=0)

# ==========================================
# 데이터 로드 & 지표 계산
# ==========================================
@st.cache_data(ttl=300)
def load_data(symbol, period_str):
    df = yf.download(symbol, period=period_str, auto_adjust=False)
    if df.empty:
        return df
    # yfinance 멀티인덱스 컬럼 평탄화
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    return df

df = load_data(ticker, period)

if df.empty:
    st.error(f"'{ticker}' 데이터를 불러올 수 없습니다. 티커명을 확인해주세요.")
    st.stop()

# 이동평균선
df["MA20"] = df["Close"].rolling(20).mean()
df["MA60"] = df["Close"].rolling(60).mean()

# RSI (14)
delta = df["Close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
rs = gain / loss.replace(0, np.nan)
df["RSI"] = 100 - (100 / (1 + rs))

# MACD (12, 26, 9)
ema12 = df["Close"].ewm(span=12, adjust=False).mean()
ema26 = df["Close"].ewm(span=26, adjust=False).mean()
df["MACD"] = ema12 - ema26
df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
df["MACD_Hist"] = df["MACD"] - df["Signal"]

# 볼린저 밴드 (20, 2)
bb_std = df["Close"].rolling(20).std()
df["BB_Upper"] = df["MA20"] + (bb_std * 2)
df["BB_Lower"] = df["MA20"] - (bb_std * 2)

# 거래량 이동평균 (20)
df["Vol_MA20"] = df["Volume"].rolling(20).mean()

# ATR (14)
high_low = df["High"] - df["Low"]
high_close = (df["High"] - df["Close"].shift()).abs()
low_close = (df["Low"] - df["Close"].shift()).abs()
tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
df["ATR"] = tr.rolling(14).mean()

# 최신 값 추출
latest = df.iloc[-1]
prev = df.iloc[-2]
current_price = float(latest["Close"])
current_atr = float(latest["ATR"]) if not np.isnan(latest["ATR"]) else current_price * 0.03

# ==========================================
# 1. 피보나치 되돌림 계산
# ==========================================
fib_df = df.tail(fib_lookback)
swing_high = float(fib_df["High"].max())
swing_low = float(fib_df["Low"].min())
diff = swing_high - swing_low

fib_levels = {
    "0.000 (고점)": swing_high,
    "0.382": swing_high - diff * 0.382,
    "0.500": swing_high - diff * 0.500,
    "0.618": swing_high - diff * 0.618,
    "0.786": swing_high - diff * 0.786,
    "1.000 (저점)": swing_low,
}

# 가장 가까운 피보나치 지지/저항 찾기
fib_below = [v for v in fib_levels.values() if v <= current_price]
fib_above = [v for v in fib_levels.values() if v > current_price]
nearest_support = max(fib_below) if fib_below else swing_low
nearest_resistance = min(fib_above) if fib_above else swing_high

# ==========================================
# 2. 컨플루언스 점수화 (5점 만점)
# ==========================================
signals = []
score = 0

# ① RSI 과매도 / 눌림목
rsi_val = float(latest["RSI"])
if rsi_val <= 35:
    score += 1
    signals.append(("RSI (14)", f"{rsi_val:.1f} (과매도/강력 눌림)", "✅ +1"))
elif rsi_val <= 45:
    score += 0.5
    signals.append(("RSI (14)", f"{rsi_val:.1f} (눌림목 진입)", "🟡 +0.5"))
else:
    signals.append(("RSI (14)", f"{rsi_val:.1f} (중립/과열)", "⬜ 0"))

# ② MACD 추세 전환
macd_cross = latest["MACD"] > latest["Signal"]
macd_rising = latest["MACD_Hist"] > prev["MACD_Hist"]
if macd_cross or macd_rising:
    score += 1
    reason = "골든크로스 유지" if macd_cross else "히스토그램 반등 중"
    signals.append(("MACD", f"{reason}", "✅ +1"))
else:
    signals.append(("MACD", "하락 모멘텀 지속", "⬜ 0"))

# ③ 볼린저 밴드 하단 이탈/지지
if current_price <= latest["BB_Lower"] * 1.02:
    score += 1
    signals.append(("볼린저 밴드", "하단선 터치/이탈 (과매도)", "✅ +1"))
else:
    signals.append(("볼린저 밴드", "밴드 내부 정상 범위", "⬜ 0"))

# ④ 거래량 실린 반등
vol_ratio = float(latest["Volume"] / latest["Vol_MA20"]) if latest["Vol_MA20"] > 0 else 1.0
is_green_candle = latest["Close"] >= latest["Open"]
if vol_ratio >= 1.2 and is_green_candle:
    score += 1
    signals.append(("거래량 반등", f"평균 대비 {vol_ratio:.1f}배 양봉", "✅ +1"))
else:
    signals.append(("거래량 반등", f"평균 대비 {vol_ratio:.1f}배", "⬜ 0"))

# ⑤ 피보나치 주요 눌림목(0.382 ~ 0.786) 위치 여부
if fib_levels["0.786"] <= current_price <= fib_levels["0.382"]:
    score += 1
    signals.append(("피보나치 위치", "핵심 되돌림 구간 (0.382~0.786)", "✅ +1"))
else:
    signals.append(("피보나치 위치", "핵심 구간 외", "⬜ 0"))

# 상태 문구
if score >= 4:
    verdict = "🔥 강력 눌림목 (분할 매수 적극 검토)"
elif score >= 2.5:
    verdict = "🟡 관심 구간 (추가 확인 후 접근)"
else:
    verdict = "⚪ 관망 구간 (추세 확인 필요)"

# ==========================================
# 상단 KPI 요약
# ==========================================
col1, col2, col3, col4 = st.columns(4)
change_pct = (current_price - float(prev["Close"])) / float(prev["Close"]) * 100
col1.metric(f"{ticker} 현재가", f"${current_price:,.2f}", f"{change_pct:+.2f}%")
col2.metric("컨플루언스 매수 매력도", f"{score:.1f} / 5.0", verdict.split(" ")[1])
col3.metric("가까운 피보나치 지지선", f"${nearest_support:,.2f}", f"{(nearest_support - current_price)/current_price*100:+.1f}%")
col4.metric("14일 평균 변동폭 (ATR)", f"${current_atr:,.2f}", f"{current_atr/current_price*100:.1f}%")

st.info(f"**종합 시그널:** {verdict}")

# ==========================================
# 차트 (캔들 + 이평선 + 볼린저 + 피보나치 + 평단가 + 거래량)
# ==========================================
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
    row_heights=[0.75, 0.25]
)

# 캔들스틱
fig.add_trace(go.Candlestick(
    x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
    name="주가"
), row=1, col=1)

# 이동평균선
fig.add_trace(go.Scatter(x=df.index, y=df["MA20"], name="MA20", line=dict(color="orange", width=1.2)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["MA60"], name="MA60", line=dict(color="blue", width=1.2)), row=1, col=1)

# 볼린저 밴드
fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB 상단", line=dict(color="gray", width=1, dash="dot")), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB 하단", line=dict(color="gray", width=1, dash="dot")), row=1, col=1)

# 피보나치 라인
fib_colors = {
    "0.000 (고점)": "rgba(255,0,0,0.6)",
    "0.382": "rgba(255,165,0,0.7)",
    "0.500": "rgba(255,215,0,0.8)",
    "0.618": "rgba(0,128,0,0.8)",
    "0.786": "rgba(0,0,255,0.7)",
    "1.000 (저점)": "rgba(128,0,128,0.6)",
}
for label, price in fib_levels.items():
    fig.add_hline(
        y=price, line_dash="dash", line_color=fib_colors[label], line_width=1,
        annotation_text=f"Fib {label}: ${price:,.2f}", annotation_position="right",
        row=1, col=1
    )

# 내 평단가 라인
if my_shares > 0:
    fig.add_hline(
        y=my_avg_price, line_dash="solid", line_color="magenta", line_width=2,
        annotation_text=f"내 평단가: ${my_avg_price:,.2f}", annotation_position="left",
        row=1, col=1
    )

# 거래량
vol_colors = ["red" if c >= o else "blue" for c, o in zip(df["Close"], df["Open"])]
fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="거래량", marker_color=vol_colors), row=2, col=1)

fig.update_layout(
    height=650, xaxis_rangeslider_visible=False,
    margin=dict(l=10, r=120, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
)
st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 하단 탭 구성
# ==========================================
tab1, tab2, tab3 = st.tabs(["🎯 컨플루언스 상세", "💼 평단가 & 물타기 시뮬레이터", "🧭 시나리오 & 리스크 가이드"])

with tab1:
    st.subheader("다중 지표 체크리스트")
    sig_df = pd.DataFrame(signals, columns=["지표", "현재 상태", "점수"])
    st.dataframe(sig_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("내 포지션 현황 및 추가 매수(물타기) 시뮬레이션")
    cur_eval = my_shares * current_price
    cur_cost = my_shares * my_avg_price
    cur_pnl = cur_eval - cur_cost
    cur_pnl_pct = (cur_pnl / cur_cost * 100) if cur_cost > 0 else 0

    total_shares = my_shares + add_shares
    new_cost = cur_cost + (add_shares * add_price)
    new_avg_price = (new_cost / total_shares) if total_shares > 0 else 0
    needed_rebound = ((new_avg_price - current_price) / current_price * 100) if current_price > 0 else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("현재 평가손익", f"${cur_pnl:,.2f}", f"{cur_pnl_pct:+.2f}%")
    c2.metric("물타기 후 예상 평단가", f"${new_avg_price:,.2f}", f"{new_avg_price - my_avg_price:+.2f} $")
    c3.metric("본절까지 필요한 반등률", f"{needed_rebound:+.2f}%", f"총 {total_shares}주 보유")

    st.write(f"- **목표 익절가 (+10%):** ${new_avg_price * 1.10:,.2f}")
    st.write(f"- **목표 익절가 (+20%):** ${new_avg_price * 1.20:,.2f}")

with tab3:
    st.subheader("ATR & 피보나치 기반 대응 시나리오")
    stop_loss = nearest_support - (current_atr * 1.0)
    bull_target_1 = nearest_resistance
    bull_target_2 = swing_high

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.success(f"**📈 상승 시나리오**\n\n1차 저항: **${bull_target_1:,.2f}**\n\n2차(고점): **${bull_target_2:,.2f}**\n\n현재가 대비 +{(bull_target_1 - current_price)/current_price*100:.1f}% ~ +{(bull_target_2 - current_price)/current_price*100:.1f}% 열려 있음")
    with sc2:
        st.warning(f"**↔️ 횡보 시나리오**\n\n예상 박스권: **${nearest_support:,.2f} ~ ${nearest_resistance:,.2f}**\n\n거래량 증가 전까지 지지선 부근 분할 접근 유리")
    with sc3:
        st.error(f"**📉 이탈/리스크 관리**\n\n핵심 지지선: **${nearest_support:,.2f}**\n\nATR 반영 손절 가이드: **${stop_loss:,.2f}**\n\n(지지선 하회 후 1×ATR 이탈 시 비중 축소 고려)")
