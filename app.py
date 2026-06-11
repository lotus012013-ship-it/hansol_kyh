import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import google.generativeai as genai

st.set_page_config(
    page_title="주식 대시보드 & AI 챗봇",
    page_icon="📈",
    layout="wide"
)

# Sidebar navigation
st.sidebar.title("📊 메뉴")
page = st.sidebar.radio("페이지 선택", ["📈 주식 데이터", "🤖 AI 챗봇"])

# ────────────────────────────────────────────
# PAGE 1: 주식 데이터
# ────────────────────────────────────────────
if page == "📈 주식 데이터":
    st.title("📈 실시간 주식 데이터 대시보드")
    st.caption("글로벌 주요 종목 10개의 최신 데이터를 확인하세요.")

    STOCKS = {
        "Apple": "AAPL",
        "Microsoft": "MSFT",
        "NVIDIA": "NVDA",
        "Amazon": "AMZN",
        "Google": "GOOGL",
        "Tesla": "TSLA",
        "Meta": "META",
        "Samsung": "005930.KS",
        "TSMC": "TSM",
        "Berkshire": "BRK-B",
    }

    period = st.sidebar.selectbox("조회 기간", ["1mo", "3mo", "6mo", "1y"], index=1)

    @st.cache_data(ttl=300)
    def load_stock_summary(tickers, period):
        rows = []
        for name, ticker in tickers.items():
            try:
                info = yf.Ticker(ticker).fast_info
                hist = yf.Ticker(ticker).history(period="2d")
                if len(hist) >= 2:
                    prev_close = hist["Close"].iloc[-2]
                    last_close = hist["Close"].iloc[-1]
                    change = last_close - prev_close
                    change_pct = change / prev_close * 100
                else:
                    last_close = info.last_price
                    change = 0
                    change_pct = 0
                rows.append({
                    "종목명": name,
                    "티커": ticker,
                    "현재가": round(last_close, 2),
                    "전일대비": round(change, 2),
                    "등락률(%)": round(change_pct, 2),
                    "시가총액(B)": round(getattr(info, "market_cap", 0) / 1e9, 1),
                })
            except Exception:
                rows.append({
                    "종목명": name, "티커": ticker,
                    "현재가": "-", "전일대비": "-", "등락률(%)": "-", "시가총액(B)": "-"
                })
        return pd.DataFrame(rows)

    with st.spinner("주식 데이터 불러오는 중..."):
        df_summary = load_stock_summary(STOCKS, period)

    def color_change(val):
        if isinstance(val, (int, float)):
            return "color: #ef5350" if val < 0 else "color: #26a69a"
        return ""

    st.subheader("📋 종목 요약")
    styled = df_summary.style.applymap(color_change, subset=["전일대비", "등락률(%)"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.subheader("📊 등락률 비교")
    df_chart = df_summary[df_summary["등락률(%)"] != "-"].copy()
    df_chart["등락률(%)"] = pd.to_numeric(df_chart["등락률(%)"], errors="coerce")
    df_chart["색상"] = df_chart["등락률(%)"].apply(lambda x: "#ef5350" if x < 0 else "#26a69a")
    fig_bar = px.bar(
        df_chart, x="종목명", y="등락률(%)",
        color="색상", color_discrete_map="identity",
        title="전일 대비 등락률"
    )
    fig_bar.update_layout(showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("📉 개별 종목 차트")
    selected_name = st.selectbox("종목 선택", list(STOCKS.keys()))
    selected_ticker = STOCKS[selected_name]

    @st.cache_data(ttl=300)
    def load_history(ticker, period):
        return yf.Ticker(ticker).history(period=period)

    hist = load_history(selected_ticker, period)
    if not hist.empty:
        fig = go.Figure(data=[go.Candlestick(
            x=hist.index,
            open=hist["Open"], high=hist["High"],
            low=hist["Low"], close=hist["Close"],
            name=selected_name,
        )])
        fig.update_layout(
            title=f"{selected_name} ({selected_ticker}) 캔들차트",
            xaxis_rangeslider_visible=False
        )
        st.plotly_chart(fig, use_container_width=True)

        fig_vol = px.bar(
            hist.reset_index(), x="Date", y="Volume",
            title="거래량", color_discrete_sequence=["#5c6bc0"]
        )
        st.plotly_chart(fig_vol, use_container_width=True)
    else:
        st.warning("데이터를 불러올 수 없습니다.")


# ────────────────────────────────────────────
# PAGE 2: Gemini 챗봇
# ────────────────────────────────────────────
elif page == "🤖 AI 챗봇":
    st.title("🤖 Gemini AI 챗봇")
    st.caption("Google Gemini API를 활용한 AI 대화 서비스입니다.")

    # st.secrets에서 API Key 로드 (Streamlit Cloud Secrets 사용)
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        st.error("⚠️ Gemini API Key가 설정되지 않았습니다.")
        st.info("Streamlit Community Cloud → 앱 설정 → Secrets에 `GEMINI_API_KEY`를 등록하세요.")
        st.stop()

    with st.sidebar:
        st.subheader("⚙️ 설정")
        model_name = st.selectbox("모델 선택", [
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-1.5-pro",
        ])
        if st.button("대화 초기화"):
            st.session_state.messages = []
            st.rerun()

    # Gemini 초기화
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)
    except Exception as e:
        st.error(f"API 초기화 실패: {e}")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("메시지를 입력하세요..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("답변 생성 중..."):
                try:
                    history = []
                    for m in st.session_state.messages[:-1]:
                        role = "user" if m["role"] == "user" else "model"
                        history.append({"role": role, "parts": [m["content"]]})

                    chat = model.start_chat(history=history)
                    response = chat.send_message(prompt)
                    answer = response.text
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    err_msg = f"오류 발생: {e}"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})
