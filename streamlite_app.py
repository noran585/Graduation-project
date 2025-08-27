import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import google.generativeai as genai

# -------- PAGE CONFIG --------
st.set_page_config(page_title="COIN50 Index", layout="wide")

# -------- THEME SWITCH + TITLE --------
top_col1, top_col2, top_col3 = st.columns([1, 8, 1])

with top_col1:
    mode = st.radio("🌙", ["🌞 Light", "🌙 Dark"], label_visibility="collapsed")

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
st.session_state.dark_mode = mode == "🌙 Dark"

if st.session_state.dark_mode:
    st.markdown("""
        <style>
        .main, body, .block-container {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        </style>
    """, unsafe_allow_html=True)

with top_col2:
    st.markdown("""
        <div style='margin-top: -50px;'>
            <h1 style='text-align: center;'>From Code to Coin 💻🪙🔗</h1>
            <p style='text-align: center; color: gray; font-size: 18px;'>
                Smart Insights. Real Data. Smarter Crypto Decisions.
            </p>
            <p style='text-align: center; color: black; font-size: 15.5px; margin-top: -5px;'>
                👩‍💻 Created with passion by <strong>Mariam Abdelhamid</strong>, <strong>Nouran Amr</strong>, <strong>Berbara Romany</strong>, and <strong>Reem Ibrahim</strong>
            </p>
        </div>
    """, unsafe_allow_html=True)

# -------- TABS --------
tab1, tab2, tab3 = st.tabs(["Prediction and Insights", "COIN50 Constituents", "Agentic AI"])

# -------- TAB 1 --------
with tab1:
    st.markdown("### 🧠 Project Introduction")
    st.markdown("""
This graduation project focuses on analyzing and forecasting the cryptocurrency market using the Coinbase 50 Index (COIN50), 
which tracks the top 50 digital assets on Coinbase. The project integrates advanced data science methods—including time series 
forecasting, machine learning, and deep learning models—to understand market trends, predict asset returns, and generate insights 
for smarter investment decisions.

Through data engineering, feature extraction, and the use of models like XGBoost, LSTM, and Transformer architectures, 
the project aims to build accurate predictive systems that help visualize and interpret market movements. In addition to 
technical modeling, the project explores macroeconomic influences and real-world events that impact crypto prices.

By applying these techniques on the COIN50 Index, the project delivers a real-time, interactive tool that aligns with Egypt’s 
Vision 2030 and supports the shift toward digital financial inclusion, AI innovation, and economic sustainability.
    """)
    forecast_data = {
    "2025-06-21": {
        "avg_predicted_return": -0.003490,
        "forecasted_price": 391.72,
        "low_interval": 387.71,
        "high_interval": 395.73
    },
    "2025-06-22": {
        "avg_predicted_return": 0.003575,
        "forecasted_price": 389.20,
        "low_interval": 363.09,
        "high_interval": 415.30
    },
    "2025-06-23": {
        "avg_predicted_return": 0.000673,
        "forecasted_price": 365.29,
        "low_interval": 361.56,
        "high_interval": 369.01
    }
}

    st.subheader("📈 Coinbase 50 Index Trend ")
    import streamlit as st
import pandas as pd

# Create the table data
data = {
    "Date": ["2025-06-21", "2025-06-22", "2025-06-23"],
    "Actual Price": [387.81, 365.04, None],
    "Predicted Return": [-0.00349, 0.003575, 0.000673],
    "Forecasted Price": [391.72, 389.20, 365.29],
    "Low Interval": [387.71, 363.09, 361.56],
    "High Interval": [395.73, 415.30, 369.01]
}

# Create a DataFrame
forecast_df = pd.DataFrame(data)

# Title and display in Streamlit
st.subheader("📊 COIN50 Forecast vs Actual Summary")
st.dataframe(forecast_df.style.format({
    "Actual Price": "{:.2f}",
    "Predicted Return": "{:.6f}",
    "Forecasted Price": "{:.2f}",
    "Low Interval": "{:.2f}",
    "High Interval": "{:.2f}"
}))

    #dfa=pd.read_csv('actual.csv')
    #dfv=pd.read_csv('average_prediction.csv')

    #fig = px.line(dfa, x="Date", y="Actual", title="Coinbase 50 Index Trend", markers=True)
    #st.plotly_chart(fig, use_container_width=True)
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Load data
dfa = pd.read_csv('actual.csv')
dfv = pd.read_csv('average_prediction.csv')

# Convert Date columns to datetime
dfa['Date'] = pd.to_datetime(dfa['Date'])
dfv['Date'] = pd.to_datetime(dfv['Date'])

# Create figure
fig = go.Figure()

# Add Actual line
fig.add_trace(go.Scatter(
    x=dfa['Date'],
    y=dfa['Actual'],
    mode='lines+markers',
    name='Actual',
    line=dict(color='green')
))

# Add Forecast line
fig.add_trace(go.Scatter(
    x=dfv['Date'],
    y=dfv['average_prediction'],
    mode='lines+markers',
    name='Forecast',
    line=dict(color='red', dash='dash')
))

# Highlight only the *last point* of prediction (e.g. 2025-06-23)
highlight_date = pd.to_datetime('2025-06-23')

# نجيب آخر نقطة بس لليوم ده (لو فيه تكرار)
highlight_point = dfv[dfv['Date'] == highlight_date].tail(1)

if not highlight_point.empty:
    fig.add_trace(go.Scatter(
        x=highlight_point['Date'],
        y=highlight_point['average_prediction'],
        mode='markers+text',
        name='',  # <-- نشيل الاسم من هنا عشان مفيش مربع أزرق في الـ legend
        marker=dict(color='blue', size=12, symbol='circle'),
        text=["Final Forecast"],
        textposition='top center',
        showlegend=False  # <-- دي أهم حاجة تمنع ظهور المربع الأزرق الفاتح
    ))


# Customize layout
fig.update_layout(
    title="Actual vs Forecast with Highlighted Final Prediction",
    xaxis_title="Date",
    yaxis_title="COIN50 Return",
    legend=dict(x=0.01, y=0.99),
    template="plotly_white"
)

# Show in Streamlit
st.plotly_chart(fig, use_container_width=True)



# -------- TAB 2 --------
with tab2:
    st.subheader("📘 Overview of the COIN50 Index")
    st.markdown("""
The Coinbase 50 Index (COIN50) represents the top 50 cryptocurrencies traded on the Coinbase exchange.
It is weighted by market capitalization and liquidity, rebalanced quarterly to reflect evolving market dynamics.
COIN50 provides investors and analysts a clear and concise overview of the most influential crypto assets in the ecosystem.
    """)

    coin_data = {
        "Component": [
            "Bitcoin", "Ethereum", "XRP", "Solana", "Dogecoin", "Cardano", "Bitcoin Cash", "Chainlink",
            "Stellar Lumen", "Avalanche", "Shiba Inu", "Litecoin", "Polkadot", "Uniswap Protocol Token", "Pepe (pepe.vip)",
            "Aave", "Aptos", "Internet Computer", "Near", "Ethereum Classic", "Polygon Ecosystem Token",
            "Artificial Superintelligence Alliance", "Maker", "Render Network", "Cosmos", "Quant", "Algorand", "BONK",
            "Celestia", "Injective", "Stacks", "Convex Finance", "The Graph", "Curve DAO Token", "Aerodrome Finance",
            "Lido DAO", "The Sandbox", "JasmyCoin", "Tezos", "Decentraland", "ApeCoin", "Compound", "Helium",
            "Axie Infinity Shards", "Chiliz", "Akash Network", "1inch", "Livepeer", "Synthetix", "Oasis"
        ],
        "Weight": [
            51.14, 22.73, 9.46, 5.68, 1.88, 1.58, 0.69, 0.63, 0.58, 0.58, 0.51, 0.48, 0.43, 0.35, 0.32, 0.30, 0.21,
            0.20, 0.19, 0.19, 0.13, 0.13, 0.13, 0.12, 0.12, 0.11, 0.11, 0.08, 0.08, 0.08, 0.07, 0.06, 0.06, 0.06,
            0.05, 0.05, 0.05, 0.05, 0.04, 0.04, 0.04, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01
        ]
    }

    df_constituents = pd.DataFrame(coin_data)
    top10 = df_constituents.sort_values(by="Weight", ascending=False).head(10)

    fig_weights = px.bar(
        top10, x="Component", y="Weight", title="Top 10 COIN50 Constituents",
        labels={"Component": "Cryptocurrency", "Weight": "Weight (%)"}
    )
    fig_weights.update_traces(marker_color='blue')
    st.plotly_chart(fig_weights, use_container_width=True)

    st.markdown("### 📋 Full COIN50 Table")
    st.dataframe(df_constituents, use_container_width=True)

    st.markdown("---")
    st.markdown("🔗 [Visit the Official Coinbase Index Page](https://www.coinbase.com/prime/indexes)")

# -------- TAB 3 --------
with tab3:
    st.subheader("🤖 Agentic AI-Powered Crypto Assistant")
    try:
        API_KEY = "AIzaSyA2R5r3D0CkyWQd3nf3FKkAVeDAFswJzEM"
        genai.configure(api_key=API_KEY)
        model = genai.GenerativeModel(model_name="gemini-1.5-flash")

        prompt = st.text_input("Ask anything about crypto (e.g., Bitcoin, Ethereum, blockchain):")
        if prompt:
            with st.spinner("Thinking with Gemini..."):
                response = model.generate_content(prompt)
                st.success("🤖 " + response.text)
    except Exception as e:
        st.error(f"❌ Error: {e}")

# -------- FOOTER --------
st.markdown("<hr style='margin-top: 40px;'>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Made with ❤ for Graduation Project | 2025 — From Code to Coin</p>", unsafe_allow_html=True)
