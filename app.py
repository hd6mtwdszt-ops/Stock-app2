import streamlit as st
import yfinance as yf
import backtrader as bt
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

st.set_page_config(page_title="주식 백테스팅 & 사이클 진단기", page_icon="📊", layout="wide")

# ==========================================
# 1. Backtrader 전략 (20/60일선 추세 추종)
# ==========================================
class SmaCrossStrategy(bt.Strategy):
    params = (('fast', 20), ('slow', 60))

    def __init__(self):
        self.sma_fast = bt.indicators.SimpleMovingAverage(self.data.close, period=self.p.fast)
        self.sma_slow = bt.indicators.SimpleMovingAverage(self.data.close, period=self.p.slow)
        self.crossover = bt.indicators.CrossOver(self.sma_fast, self.sma_slow)
        self.order = None

    def notify_order(self, order):
        if order.status in [order.Completed, order.Canceled, order.Margin, order.Rejected]:
            self.order = None

    def next(self):
        if self.order:
            return
        if not self.position and self.crossover > 0:
            self.order = self.buy()
        elif self.position and self.crossover < 0:
            self.order = self.sell()

# ==========================================
# 2. 데이터 수집 & 백테스팅 함수
# ==========================================
@st.cache_data(ttl=3600)
def fetch_data(ticker: str, years: int):
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * years)
    df = yf.download(ticker, start=start_date.strftime('%Y-%m-%d'),
                     end=end_date.strftime('%Y-%m-%d'), progress=False)
    if df.empty:
        return None, {}
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    try:
        info = yf.Ticker(ticker).info
    except Exception:
        info = {}
    return df, info

def run_backtest(df: pd.DataFrame, initial_cash: float = 10000.0):
    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=df))
    cerebro.addstrategy(SmaCrossStrategy, fast=20, slow=60)
    cerebro.broker.setcash(initial_cash)
    cerebro.broker.setcommission(commission=0.001)
    cerebro.addsizer(bt.sizers.PercentSizer, percents=95)

    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', riskfreerate=0.03)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')

    strat = cerebro.run()[0]
    final_val = cerebro.broker.getvalue()

    total_ret = (final_val - initial_cash) / initial_cash * 100
    sharpe = strat.analyzers.sharpe.get_analysis().get('sharperatio', None)
    max_dd = strat.analyzers.drawdown.get_analysis().get('max', {}).get('drawdown', 0.0)
    trades = strat.analyzers.trades.get_analysis()
    closed = trades.get('total', {}).get('closed', 0)
    won = trades.get('won', {}).get('total', 0)
    win_rate = (won / closed * 100) if closed > 0 else 0.0

    bh_ret = (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100
    bh_mdd = abs(((df['Close'] / df['Close'].cummax()) - 1).min() * 100)

    return {
        'sma_ret': total_ret, 'sma_mdd': max_dd, 'sharpe': sharpe,
        'closed': closed, 'won': won, 'win_rate': win_rate,
        'bh_ret': bh_ret, 'bh_mdd': bh_mdd
    }

# ==========================================
# 3. 웹 UI 구성
# ==========================================
st.title("📊 주식 백테스팅 & 사이클 진단기")
st.caption("티커명만 입력하면 5년 백테스팅, 추세 진단, 내 평단가 맞춤 대응 전략을 한눈에 보여줍니다.")

with st.sidebar:
    st.header("🔍 분석 설정")
    ticker = st.text_input("종목 티커 (예: MU, NVDA, AAPL, 005930.KS)", value="MU").strip().upper()
    years = st.slider("분석 기간 (년)", 1, 10, 5)
    st.divider()
    st.subheader("💼 내 보유 정보 (선택)")
    avg_price = st.number_input("내 평단가 (0이면 생략)", min_value=0.0, value=0.0, step=1.0)
    shares = st.number_input("보유 수량 (0이면 생략)", min_value=0.0, value=0.0, step=1.0)
    run_btn = st.button("🚀 분석 실행", type="primary", use_container_width=True)

if run_btn or ticker:
    with st.spinner(f"{ticker} 데이터를 불러와 분석 중입니다..."):
        df, info = fetch_data(ticker, years)

    if df is None or len(df) < 60:
        st.error(f"'{ticker}' 데이터를 찾을 수 없거나 기간이 너무 짧습니다. 티커명을 확인해 주세요.")
        st.stop()

    bt_res = run_backtest(df)
    close = df['Close']
    cur_price = float(close.iloc[-1])
    recent_1y = df.tail(252)
    high_52w = float(recent_1y['High'].max())
    low_52w = float(recent_1y['Low'].min())
    dd_high = (cur_price / high_52w - 1) * 100

    sma20 = float(close.rolling(20).mean().iloc[-1])
    sma60 = float(close.rolling(60).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    support_3m = float(df.tail(63)['Low'].min())
    resist_1m = float(df.tail(21)['High'].max())

    currency = info.get('currency', 'USD')
    unit = "원" if currency == "KRW" else "$"
    fmt = ",.0f" if currency == "KRW" else ",.2f"

    # 상단 핵심 지표 카드
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("현재가", f"{unit}{cur_price:{fmt}}")
    c2.metric("52주 고점 대비", f"{dd_high:+.2f}%")
    c3.metric("단순 보유 수익률", f"{bt_res['bh_ret']:+.1f}%", f"MDD -{bt_res['bh_mdd']:.1f}%", delta_color="inverse")
    c4.metric("추세 추종 수익률(20/60일)", f"{bt_res['sma_ret']:+.1f}%", f"MDD -{bt_res['sma_mdd']:.1f}%", delta_color="inverse")

    # 추세 진단 배지
    st.subheader("🧭 현재 추세 & 핵심 가격대")
    col_a, col_b = st.columns(2)
    with col_a:
        trend_text = "🟢 정배열 상승 추세 (20일 > 60일)" if sma20 > sma60 else "🔴 역배열 조정/하락 추세 (20일 < 60일)"
        ma200_text = "200일선 위 (장기 상승권)" if cur_price > sma200 else "200일선 아래 (장기 조정권)"
        st.info(f"**단·중기 추세:** {trend_text}\n\n**장기 위치:** {ma200_text}")
    with col_b:
        sharpe_str = f"{bt_res['sharpe']:.2f}" if bt_res['sharpe'] is not None else "N/A"
        st.success(
            f"**핵심 저항선(1M):** {unit}{resist_1m:{fmt}}  \n"
            f"**핵심 지지선(3M):** {unit}{support_3m:{fmt}}  \n"
            f"**전략 승률:** {bt_res['win_rate']:.1f}% ({bt_res['closed']}회 거래, 샤프 {sharpe_str})"
        )

    # 내 포지션 대응 체크리스트
    if avg_price > 0 and shares > 0:
        cost = avg_price * shares
        pnl = (cur_price - avg_price) * shares
        pnl_pct = (cur_price / avg_price - 1) * 100
        st.subheader("💼 내 포지션 진단 & 대응 체크리스트")
        st.write(f"**평단:** {unit}{avg_price:{fmt}} × {shares:g}주 (원금 {unit}{cost:{fmt}}) | **평가손익:** `{unit}{pnl:+{fmt}} ({pnl_pct:+.2f}%)`")
        st.table(pd.DataFrame([
            {"가격 구간": f"{unit}{resist_1m:{fmt}}", "의미": "1차 강한 저항선", "추천 액션": "일부 익절 또는 돌파 시 홀딩"},
            {"가격 구간": f"{unit}{avg_price:{fmt}}", "의미": "내 평단가 (본전)", "추천 액션": "부담 시 30~50% 비중 축소"},
            {"가격 구간": f"{unit}{cur_price:{fmt}}", "의미": "현재가", "추천 액션": "지지/돌파 확인 전 관망"},
            {"가격 구간": f"{unit}{support_3m:{fmt}}", "의미": "핵심 지지선 (3M 바닥)", "추천 액션": "이탈 시 손절 / 지지 시 분할 추매"},
        ]))

    # 차트 시각화
    st.subheader(f"📈 {ticker} 최근 1년 주가 & 이동평균선")
    fig, ax = plt.subplots(figsize=(12, 5))
    plot_df = df.tail(252).copy()
    ax.plot(plot_df.index, plot_df['Close'], label='Close', color='black', linewidth=1.6)
    ax.plot(plot_df.index, close.rolling(20).mean().tail(252), label='SMA 20', color='orange', linestyle='--')
    ax.plot(plot_df.index, close.rolling(60).mean().tail(252), label='SMA 60', color='blue', linestyle='--')
    ax.plot(plot_df.index, close.rolling(200).mean().tail(252), label='SMA 200', color='red', alpha=0.6)
    ax.axhline(support_3m, color='green', linestyle=':', label=f'Support ({unit}{support_3m:{fmt}})')
    ax.axhline(resist_1m, color='purple', linestyle=':', label=f'Resistance ({unit}{resist_1m:{fmt}})')
    if avg_price > 0:
        ax.axhline(avg_price, color='magenta', linewidth=1.5, label=f'My Avg ({unit}{avg_price:{fmt}})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
