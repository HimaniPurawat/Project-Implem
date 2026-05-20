import numpy as np
import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Demand Forecast Dashboard (Himani Purawat, MUJ)", layout="wide")
st.title("📈 Forecasting at scale - (Himani Purawat, MUJ)")

def get_accuracy(actual, forecast):
    mask = ~np.isnan(forecast) & ~np.isnan(actual) & (actual != 0)
    a, f = np.array(actual)[mask], np.array(forecast)[mask]
    if len(a) == 0: return 0
    mape = np.mean(np.abs((a - f) / a)) * 100
    return max(0, 100 - mape)

# 1. Sidebar - Data Upload
uploaded_file = st.sidebar.file_uploader("Upload your data [.csv]", type=['csv'])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    # 2. Controls
    st.sidebar.header("Global Filters")
    kpi_type = st.sidebar.selectbox("Category", ["brand", "store_type"])
    options = ["All"] + list(df[kpi_type].unique())
    selected = st.sidebar.selectbox(f"Select {kpi_type}", options)
    granularity = st.sidebar.radio("Granularity", ["Daily", "Weekly", "Monthly"])
    periods = st.sidebar.slider("Weeks to Forecast", 1, 104, 52)
    
    # 3. Processing
    df['ds'] = pd.to_datetime(df['ds'], dayfirst=True)
    filtered_df = df if selected == "All" else df[df[kpi_type] == selected]
    daily_volume = filtered_df.groupby('ds').agg({'quantity': 'sum'}).reset_index().sort_values('ds').set_index('ds')

    # . Data Resampling
    resample_map = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}
    daily_volume = daily_volume.resample(resample_map[granularity]).sum().reset_index()

    df = daily_volume.rename(columns={'quantity': 'y'})

    # 4. Modeling
    if not df.empty:
        #Prophet AI
        model = Prophet()
        model.fit(df)
        future = model.make_future_dataframe(periods=periods, freq='W')
        forecast = model.predict(future)
        # Convenstional mothods 
        #Moving Average including future dates from forecast dataframe to calulate MA for future dates
        df_combined = forecast[['ds']].merge(df[['ds', 'y']], on='ds', how='left')
        df_combined['MA_future'] = df_combined['y'].ffill().rolling(window=3).mean()
        df_combined['ES_future'] = df_combined['y'].ffill().ewm(alpha=0.3, adjust=False).mean()
        historical_rows = len(df)
        X_train = np.arange(historical_rows).reshape(-1, 1)
        y_train = df['y'].values
        # 2. Fit the actual LinearRegression model
        reg_model = LinearRegression().fit(X_train, y_train)
        # 3. Predict for the entire timeline (Historical + Future)
        X_all = np.arange(len(df_combined)).reshape(-1, 1)
        df_combined['Reg_future'] = reg_model.predict(X_all)

        # 5. Interactive Visuals / UI Grid Layout (2x2)
        # Row 1
        col1, col2 = st.columns(2)
        #moving average
        with col1:
          # Plotting Moving Average only
            fig1 = go.Figure()
            # Add Historical Actuals    
            fig1.add_trace(go.Scatter(x=df['ds'], y=df['y'], mode='markers', name='Actuals', marker=dict(color='black', size=3)))
            # Add MA Forecast (Line covers both history and future dates from 'forecast')
            fig1.add_trace(go.Scatter(x=df_combined['ds'], y=df_combined['MA_future'], mode='lines', name='MA Forecast', line=dict(color="#2ECC71", width=3)))
            fig1.update_layout(title=f"Moving Average Forecast for {kpi_type}-{selected} ({granularity})", 
                               showlegend=True, xaxis_rangeslider_visible=False,
                                   legend=dict(orientation="h",yanchor="top", y=0.99,
                                               xanchor="right", x=0.99))
            st.plotly_chart(fig1, use_container_width=True, key="plot_ma")
            acc = get_accuracy(df_combined['y'], df_combined['MA_future'])
            st.metric("Accuracy", f"{acc:.1f}%")

          #exponential smoothing
        with col2:
            fig2 = go.Figure()
            # Add Historical Actuals
            fig2.add_trace(go.Scatter(x=df['ds'], y=df['y'], mode='markers', name='Actuals', marker=dict(color='black', size=3)))
            fig2.add_trace(go.Scatter(x=df_combined['ds'], y=df_combined['ES_future'], mode='lines', name='ES Forecast', line=dict(color="#3498DB", width=3)))
            fig2.update_layout(title=f"Exponential Smoothing Forecast for {kpi_type}-{selected} ({granularity})",
                               showlegend=True, xaxis_rangeslider_visible=False
                                   ,legend=dict(orientation="h",yanchor="top", y=0.99,
                                               xanchor="right", x=0.99))
            st.plotly_chart(fig2, use_container_width=True, key="plot_es")
            acc = get_accuracy(df_combined['y'], df_combined['ES_future'])
            st.metric("Accuracy",f"{acc:.1f}%"  )
        # Row 2
        col3, col4 = st.columns(2)
        with col3:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=df['ds'], y=df['y'], mode='markers', name='Actuals', marker=dict(color='black', size=3)))
            fig3.add_trace(go.Scatter(x=df_combined['ds'], y=df_combined['Reg_future'], mode='lines', name='Reg Forecast', line=dict(color="#CF14E4", width=3)))
            fig3.update_layout(title=f"Regression Forecast for {kpi_type}-{selected} ({granularity})",
                               showlegend=True, xaxis_rangeslider_visible=False
                                   ,legend=dict(orientation="h",yanchor="top", y=0.99,
                                               xanchor="right", x=0.99))
            st.plotly_chart(fig3, use_container_width=True, key="plot_reg")
            acc = get_accuracy(df_combined['y'], df_combined['Reg_future'])
            st.metric("Accuracy", f"{acc:.1f}%")

        with col4:
            fig4 = plot_plotly(model, forecast) # Interactive Plotly chart
            fig4.update_layout(title= f"Prophet Forecast for {kpi_type} - {selected} ({granularity})", 
                               showlegend=False, xaxis_title=None, yaxis_title=None, xaxis_rangeslider_visible=False)
            st.plotly_chart(fig4, use_container_width=True, key="plot4")
            acc = get_accuracy(forecast['trend'], forecast['yhat'])
            st.metric("Accuracy", f"{acc:.1f}%") 

        # 6. Data Downloads
        st.sidebar.download_button("Download: MA/ES/Reg CSV", 
                                   df_combined.to_csv(index=False), 
                                   "ma_es_reg_results.csv")
        st.sidebar.download_button("Download: Prophet CSV", 
                                   forecast.to_csv(index=False), 
                                   "prophet_results.csv")
    else:
        st.error("No data found for this category.")
else:
    st.info("Please upload a CSV file to get started.")
