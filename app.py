"""
Enhanced Time Series Forecasting Application
Features: Seasonality Decomposition, Anomaly Detection, Confidence Score, Scenarios, Insights
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import timedelta
import os
import sys

# Add utils to path
sys.path.append(os.path.dirname(__file__))

from utils.data_validator import TimeSeriesValidator
from utils.prophet_api_client import ProphetAPIClient
from utils.export_utils import ExportManager

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Advanced Forecast App 🔮",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------
st.markdown("""
<style>
.main-header { font-size: 2.5rem; font-weight: bold; color: #1f77b4; }
.sub-header { font-size: 1.5rem; font-weight: bold; margin-top: 2rem; }
.insight-box { padding: 1rem; border-radius: 0.5rem; background-color: #fff3cd; border-left: 4px solid #ffc107; }
.confidence-high { color: #28a745; font-weight: bold; }
.confidence-medium { color: #ffc107; font-weight: bold; }
.confidence-low { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------

def detect_anomalies(df, date_col, value_col):
    """Detect outliers using IQR method"""
    Q1 = df[value_col].quantile(0.25)
    Q3 = df[value_col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    anomalies = df[(df[value_col] < lower_bound) | (df[value_col] > upper_bound)]
    return anomalies, lower_bound, upper_bound

def calculate_confidence_score(mape, rmse, data_std):
    """Calculate model confidence score (0-100%)"""
    # MAPE component (lower is better)
    mape_score = max(0, 100 - mape * 2)  # MAPE of 50% = 0 score
    
    # RMSE component (relative to std)
    rmse_ratio = (rmse / data_std * 100) if data_std > 0 else 100
    rmse_score = max(0, 100 - rmse_ratio)
    
    # Combined score
    confidence = (mape_score * 0.6 + rmse_score * 0.4)
    return min(100, max(0, confidence))

def generate_insights(df, forecast_df, metrics, date_col, value_col):
    """Generate automated insights about the forecast"""
    insights = []
    
    # Trend analysis
    recent_avg = df[value_col].tail(30).mean()
    forecast_avg = forecast_df['yhat'].mean()
    change_pct = ((forecast_avg - recent_avg) / recent_avg) * 100
    
    if abs(change_pct) > 10:
        direction = "increase" if change_pct > 0 else "decrease"
        insights.append(f"📈 Expected {direction} of {abs(change_pct):.1f}% compared to recent values")
    else:
        insights.append(f"➡️ Forecast remains relatively stable (±{abs(change_pct):.1f}%)")
    
    # Seasonality
    if 'seasonal' in forecast_df.columns:
        seasonal_strength = forecast_df['seasonal'].std()
        if seasonal_strength > df[value_col].std() * 0.1:
            insights.append("🔄 Strong seasonal patterns detected in your data")
    
    # Accuracy
    if metrics:
        mape = metrics.get('mape', 0)
        if mape < 5:
            insights.append(f"✅ Excellent forecast accuracy (MAPE: {mape:.1f}%)")
        elif mape < 10:
            insights.append(f"👍 Good forecast accuracy (MAPE: {mape:.1f}%)")
        elif mape < 20:
            insights.append(f"⚠️ Moderate forecast accuracy (MAPE: {mape:.1f}%)")
        else:
            insights.append(f"❗ Low forecast accuracy (MAPE: {mape:.1f}%) - consider more data or different model")
    
    # Volatility
    cv = (df[value_col].std() / df[value_col].mean()) * 100
    if cv > 30:
        insights.append(f"📊 High data volatility (CV: {cv:.1f}%) - wider confidence intervals expected")
    
    return insights

def create_scenarios(forecast_df):
    """Create best/worst/expected scenarios"""
    scenarios = {
        'expected': forecast_df['yhat'].values,
        'optimistic': forecast_df['yhat_upper'].values,
        'pessimistic': forecast_df['yhat_lower'].values
    }
    return scenarios

# -------------------------------------------------
# SESSION STATE
# -------------------------------------------------
for key, default in {
    "data_loaded": False,
    "cleaned_data": None,
    "date_col": None,
    "value_col": None,
    "model_fitted": False,
    "forecast_generated": False,
    "forecast_data": None,
    "metrics_data": None,
    "test_predictions": None,
    "comparison_data": None,
    "anomalies": None,
    "horizon": 365,
    "params": {},
    "model_type": "prophet",
    "test_size": 0.2,
    "n_train": 0,
    "n_test": 0
}.items():
    st.session_state.setdefault(key, default)

# -------------------------------------------------
# API CLIENT
# -------------------------------------------------
if "prophet_client" not in st.session_state:
    st.session_state.prophet_client = ProphetAPIClient()

export_manager = ExportManager()

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown('<p class="main-header">Advanced Forecast Application 🔮</p>', unsafe_allow_html=True)
st.markdown("**AI-Powered Time Series Forecasting** with Prophet, ARIMA, and ETS")

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")
    
    if st.button("🔄 Reset Application"):
        st.session_state.clear()
        st.rerun()
    
    st.markdown("---")
    
    # Advanced options
    st.markdown("### 🎨 Display Options")
    show_anomalies = st.checkbox("Show Anomalies", value=True)
    show_decomposition = st.checkbox("Show Seasonality Decomposition", value=False)
    show_insights = st.checkbox("Show AI Insights", value=True)
    show_scenarios = st.checkbox("Show Forecast Scenarios", value=True)
    
    st.markdown("---")
    st.markdown("### 📚 Model Info")
    st.markdown("""
    **Prophet**: Best for seasonal data  
    **ARIMA**: Classical approach  
    **ETS**: Exponential smoothing
    """)

# -------------------------------------------------
# 1. DATA LOADING
# -------------------------------------------------
st.markdown('<p class="sub-header">1. Data Upload 📊</p>', unsafe_allow_html=True)

col1, col2 = st.columns([3, 1])
with col1:
    uploaded_file = st.file_uploader("Choose a CSV file with continuous time series data", type=["csv"])
with col2:
    if st.button("📥 Download Sample Data"):
        st.info("Sample data feature - add your sample CSV here")

if uploaded_file and not st.session_state.data_loaded:
    df = pd.read_csv(uploaded_file)
    validator = TimeSeriesValidator()

    # Check if this is transactional data that needs aggregation
    if len(df.columns) > 2:
        st.info("🔍 Detected multi-column dataset. Checking if aggregation is needed...")
        
        # Try to detect date column
        date_col = validator.detect_date_column(df)
        if date_col:
            # Check if transactional (many rows per date)
            unique_dates = df[date_col].nunique()
            total_rows = len(df)
            
            if total_rows > unique_dates * 5:
                st.warning(f"📊 **Transactional Data Detected!** ({total_rows} rows for {unique_dates} dates)")
                st.info("This dataset needs to be aggregated into a time series format.")
                
                # Show aggregation options
                st.markdown("### 🔧 Choose Aggregation Method:")
                
                agg_method = st.radio(
                    "How should we aggregate the data?",
                    ["Count records per day", "Sum values per day", "Average values per day"],
                    help="Select how to convert your transactional data to time series"
                )
                
                if st.button("🔄 Convert to Time Series"):
                    with st.spinner("Converting to time series..."):
                        from utils.data_preprocessor import DataPreprocessor
                        preprocessor = DataPreprocessor()
                        
                        method_map = {
                            "Count records per day": "count",
                            "Sum values per day": "sum",
                            "Average values per day": "mean"
                        }
                        
                        df = preprocessor.aggregate_transactional_data(
                            df, 
                            date_col, 
                            method=method_map[agg_method]
                        )
                        
                        st.success(f"✓ Converted to time series with {len(df)} data points!")
                        st.dataframe(df.head())
                        
                        # Continue with validation
                        date_col = 'date'
                        value_col = 'value'
                else:
                    st.stop()
            else:
                date_col = validator.detect_date_column(df)
                value_col = validator.detect_value_column(df, date_col)
        else:
            st.error("Could not detect date column")
            st.stop()
    else:
        date_col = validator.detect_date_column(df)
        value_col = validator.detect_value_column(df, date_col)

    # Validate the time series
    is_valid, msg, clean_df = validator.validate_time_series(df, date_col, value_col)

    if not is_valid:
        st.error(msg)
        st.info("💡 **Tips:**")
        st.markdown("""
        - For **transactional data** (multiple records per day): The app will aggregate automatically
        - For **categorical data**: Use continuous numerical values (not categories like 0,1,2)
        - For **date format errors**: Supported formats include DD-MM-YYYY, YYYY-MM-DD, DD/MM/YYYY
        """)
        st.stop()

    st.session_state.data_loaded = True
    st.session_state.cleaned_data = clean_df
    st.session_state.date_col = date_col
    st.session_state.value_col = value_col
    
    # Detect anomalies
    anomalies_df, lower, upper = detect_anomalies(clean_df, date_col, value_col)
    st.session_state.anomalies = anomalies_df

    st.success(msg)
    
    # Show data preview with anomalies highlighted
    st.markdown("### 📋 Data Preview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", len(clean_df))
    with col2:
        st.metric("Anomalies Detected", len(anomalies_df))
    with col3:
        st.metric("Data Quality", f"{((len(clean_df) - len(anomalies_df)) / len(clean_df) * 100):.1f}%")
    
    st.dataframe(clean_df.head(10))

# -------------------------------------------------
# 2. DATA EXPLORATION
# -------------------------------------------------
if st.session_state.data_loaded:
    st.markdown('<p class="sub-header">2. Data Exploration 🔍</p>', unsafe_allow_html=True)
    
    # Plot with anomalies
    fig = go.Figure()
    
    df = st.session_state.cleaned_data
    
    fig.add_trace(go.Scatter(
        x=df[st.session_state.date_col],
        y=df[st.session_state.value_col],
        name="Data",
        line=dict(color='blue')
    ))
    
    if show_anomalies and len(st.session_state.anomalies) > 0:
        fig.add_trace(go.Scatter(
            x=st.session_state.anomalies[st.session_state.date_col],
            y=st.session_state.anomalies[st.session_state.value_col],
            mode='markers',
            name='Anomalies',
            marker=dict(color='red', size=10, symbol='x')
        ))
    
    fig.update_layout(
        title="Historical Data with Anomaly Detection",
        xaxis_title="Date",
        yaxis_title="Value",
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Mean", f"{df[st.session_state.value_col].mean():.2f}")
    with col2:
        st.metric("Std Dev", f"{df[st.session_state.value_col].std():.2f}")
    with col3:
        st.metric("Min", f"{df[st.session_state.value_col].min():.2f}")
    with col4:
        st.metric("Max", f"{df[st.session_state.value_col].max():.2f}")

# -------------------------------------------------
# 3. PARAMETERS
# -------------------------------------------------
if st.session_state.data_loaded:
    st.markdown('<p class="sub-header">3. Model Configuration ⚙️</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    
    with col1:
        st.session_state.model_type = st.selectbox(
            "Select Model",
            ["prophet", "arima", "ets"],
            help="Prophet works best for data with strong seasonality"
        )
        
        st.session_state.horizon = st.number_input(
            "Forecast Horizon (days)",
            min_value=1,
            max_value=3650,
            value=365
        )
        
        st.session_state.test_size = st.slider(
            "Test Set Size (%)",
            min_value=0.1,
            max_value=0.5,
            value=0.2,
            step=0.05
        )
    
    with col2:
        if st.session_state.model_type == "prophet":
            params = {}
            params["seasonality_mode"] = st.selectbox("Seasonality Mode", ["additive", "multiplicative"])
            params["yearly_seasonality"] = st.selectbox("Yearly Seasonality", ["auto", True, False])
            params["weekly_seasonality"] = st.selectbox("Weekly Seasonality", ["auto", True, False])
            params["changepoint_prior_scale"] = st.slider("Changepoint Sensitivity", 0.001, 0.5, 0.05)
            st.session_state.params = params
        else:
            st.info(f"{st.session_state.model_type.upper()} uses automatic parameter optimization")
            st.session_state.params = {}

# -------------------------------------------------
# 4. TRAIN MODEL
# -------------------------------------------------
if st.session_state.data_loaded:
    st.markdown('<p class="sub-header">4. Train Model 🎯</p>', unsafe_allow_html=True)

    if st.button("🎯 Train Model", use_container_width=True, type="primary"):
        with st.spinner(f"Training {st.session_state.model_type.upper()} model..."):
            result = st.session_state.prophet_client.fit(
                st.session_state.cleaned_data,
                st.session_state.date_col,
                st.session_state.value_col,
                st.session_state.params,
                model_type=st.session_state.model_type,
                test_size=st.session_state.test_size
            )

            status = result.get("status")
            is_success = status == "success" or (isinstance(status, list) and len(status) > 0 and status[0] == "success")
            
            if is_success:
                st.session_state.model_fitted = True
                
                n_train = result.get("n_train", 0)
                n_test = result.get("n_test", 0)
                
                st.session_state.n_train = int(n_train[0] if isinstance(n_train, list) else n_train)
                st.session_state.n_test = int(n_test[0] if isinstance(n_test, list) else n_test)

                st.success(f"✓ {st.session_state.model_type.upper()} model trained successfully!")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Training Points", st.session_state.n_train)
                with col2:
                    st.metric("Test Points", st.session_state.n_test)
            else:
                st.error(result.get("message", str(result)))

# -------------------------------------------------
# 5. GENERATE FORECAST
# -------------------------------------------------
if st.session_state.model_fitted:
    st.markdown('<p class="sub-header">5. Generate Forecast 🚀</p>', unsafe_allow_html=True)

    if st.button("🚀 Generate Forecast", use_container_width=True, type="primary"):
        with st.spinner("Generating forecast..."):
            result = st.session_state.prophet_client.forecast(
                st.session_state.horizon,
                model_type=st.session_state.model_type
            )

            status = result.get("status")
            is_success = status == "success" or (isinstance(status, list) and len(status) > 0 and status[0] == "success")

            if is_success:
                st.session_state.forecast_data = pd.DataFrame(result["forecast"])
                st.session_state.forecast_generated = True
                st.success("✓ Forecast generated successfully!")
            else:
                st.error(result.get("message", str(result)))

# -------------------------------------------------
# 6. METRICS & PERFORMANCE
# -------------------------------------------------
if st.session_state.forecast_generated:
    st.markdown('<p class="sub-header">6. Model Performance 📈</p>', unsafe_allow_html=True)

    if st.button("📊 Calculate Metrics", use_container_width=True):
        with st.spinner("Calculating metrics..."):
            try:
                result = st.session_state.prophet_client.get_metrics(
                    model_type=st.session_state.model_type
                )

                status = result.get("status")
                is_success = status == "success" or (isinstance(status, list) and len(status) > 0 and status[0] == "success")
                
                if is_success:
                    metrics_raw = result["metrics"]
                    
                    st.session_state.metrics_data = {
                        'rmse': float(metrics_raw['rmse'][0] if isinstance(metrics_raw['rmse'], list) else metrics_raw['rmse']),
                        'mae': float(metrics_raw['mae'][0] if isinstance(metrics_raw['mae'], list) else metrics_raw['mae']),
                        'mape': float(metrics_raw['mape'][0] if isinstance(metrics_raw['mape'], list) else metrics_raw['mape']),
                    }
                    
                    st.session_state.test_predictions = pd.DataFrame(result["test_predictions"])
                    st.success("✓ Metrics calculated successfully!")
                else:
                    st.error(result.get("message", "Unknown error"))
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    # Display metrics with confidence score
    if st.session_state.metrics_data is not None:
        metrics = st.session_state.metrics_data
        
        # Calculate confidence score
        data_std = st.session_state.cleaned_data[st.session_state.value_col].std()
        confidence = calculate_confidence_score(metrics['mape'], metrics['rmse'], data_std)
        
        st.markdown("### 🎯 Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("RMSE", f"{metrics['rmse']:.2f}")
        with col2:
            st.metric("MAE", f"{metrics['mae']:.2f}")
        with col3:
            st.metric("MAPE", f"{metrics['mape']:.2f}%")
        with col4:
            conf_class = "high" if confidence > 80 else "medium" if confidence > 60 else "low"
            st.markdown(f"**Confidence Score**")
            st.markdown(f'<p class="confidence-{conf_class}" style="font-size: 2rem;">{confidence:.0f}%</p>', unsafe_allow_html=True)
        
        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=confidence,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Model Confidence"},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 60], 'color': "lightgray"},
                    {'range': [60, 80], 'color': "yellow"},
                    {'range': [80, 100], 'color': "lightgreen"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)

# -------------------------------------------------
# 7. TRAIN/TEST VISUALIZATION
# -------------------------------------------------
if st.session_state.test_predictions is not None:
    st.markdown('<p class="sub-header">7. Validation Results 📉</p>', unsafe_allow_html=True)
    
    test_df = st.session_state.test_predictions
    hist_df = st.session_state.cleaned_data
    n_train = st.session_state.n_train
    train_df = hist_df.iloc[:n_train]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=train_df[st.session_state.date_col],
        y=train_df[st.session_state.value_col],
        name="Training",
        line=dict(color='blue')
    ))
    
    fig.add_trace(go.Scatter(
        x=test_df["ds"],
        y=test_df["actual"],
        name="Actual (Test)",
        line=dict(color='green')
    ))
    
    fig.add_trace(go.Scatter(
        x=test_df["ds"],
        y=test_df["predicted"],
        name="Predicted (Test)",
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title="Train/Test Split - Model Validation",
        xaxis_title="Date",
        yaxis_title="Value",
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------
# 8. FORECAST VISUALIZATION WITH SCENARIOS
# -------------------------------------------------
if st.session_state.forecast_generated:
    st.markdown('<p class="sub-header">8. Forecast Results 🔮</p>', unsafe_allow_html=True)
    
    forecast_df = st.session_state.forecast_data
    hist_df = st.session_state.cleaned_data

    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=hist_df[st.session_state.date_col],
        y=hist_df[st.session_state.value_col],
        name="Historical",
        line=dict(color='blue', width=2)
    ))

    if show_scenarios:
        # Pessimistic
        fig.add_trace(go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df["yhat_lower"],
            name="Pessimistic",
            line=dict(color='red', dash='dot')
        ))
        
        # Expected
        fig.add_trace(go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df["yhat"],
            name="Expected",
            line=dict(color='orange', width=3)
        ))
        
        # Optimistic
        fig.add_trace(go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df["yhat_upper"],
            name="Optimistic",
            line=dict(color='green', dash='dot')
        ))
        
        # Confidence interval
        fig.add_trace(go.Scatter(
            x=forecast_df["ds"].tolist() + forecast_df["ds"].tolist()[::-1],
            y=forecast_df["yhat_upper"].tolist() + forecast_df["yhat_lower"].tolist()[::-1],
            fill="toself",
            name="Confidence Band",
            opacity=0.2,
            line=dict(color='rgba(255,0,0,0)')
        ))
    else:
        fig.add_trace(go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df["yhat"],
            name="Forecast",
            line=dict(color='red', width=2)
        ))

    fig.update_layout(
        title=f"{st.session_state.model_type.upper()} Forecast - Next {st.session_state.horizon} Days",
        xaxis_title="Date",
        yaxis_title="Value",
        height=600,
        hovermode='x unified'
    )

    st.plotly_chart(fig, use_container_width=True)
    
    # AI Insights
    if show_insights and st.session_state.metrics_data:
        st.markdown("### 🤖 AI-Generated Insights")
        insights = generate_insights(
            hist_df, 
            forecast_df, 
            st.session_state.metrics_data,
            st.session_state.date_col,
            st.session_state.value_col
        )
        
        for insight in insights:
            st.markdown(f'<div class="insight-box">{insight}</div>', unsafe_allow_html=True)
            st.markdown("")

# -------------------------------------------------
# 9. SEASONALITY DECOMPOSITION
# -------------------------------------------------
if st.session_state.forecast_generated and show_decomposition:
    st.markdown('<p class="sub-header">9. Seasonality Analysis 📊</p>', unsafe_allow_html=True)
    
    try:
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        df = st.session_state.cleaned_data
        df_indexed = df.set_index(st.session_state.date_col)
        
        # Determine period
        freq_map = {'D': 7, 'W': 52, 'M': 12, 'Q': 4, 'Y': 1}
        period = 12  # default monthly
        
        result = seasonal_decompose(
            df_indexed[st.session_state.value_col], 
            model='additive', 
            period=period,
            extrapolate_trend='freq'
        )
        
        # Create subplots
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=('Original', 'Trend', 'Seasonal', 'Residual'),
            vertical_spacing=0.05
        )
        
        dates = df_indexed.index
        
        fig.add_trace(go.Scatter(x=dates, y=result.observed, name='Original'), row=1, col=1)
        fig.add_trace(go.Scatter(x=dates, y=result.trend, name='Trend'), row=2, col=1)
        fig.add_trace(go.Scatter(x=dates, y=result.seasonal, name='Seasonal'), row=3, col=1)
        fig.add_trace(go.Scatter(x=dates, y=result.resid, name='Residual'), row=4, col=1)
        
        fig.update_layout(height=800, showlegend=False, title_text="Seasonality Decomposition")
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.warning(f"Could not perform decomposition: {str(e)}")

# -------------------------------------------------
# 10. MODEL COMPARISON
# -------------------------------------------------
if st.session_state.model_fitted:
    st.markdown('<p class="sub-header">10. Model Comparison 🏆</p>', unsafe_allow_html=True)
    
    st.info(f"Currently trained: **{st.session_state.model_type.upper()}**")
    
    if st.button("🔍 Compare All Models", use_container_width=True):
        try:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            models = ["prophet", "arima", "ets"]
            all_metrics = {}
            errors = []
            
            for idx, model in enumerate(models):
                status_text.info(f"Training {model.upper()}... ({idx+1}/{len(models)})")
                progress_bar.progress((idx) / len(models))
                
                try:
                    fit_result = st.session_state.prophet_client.fit(
                        st.session_state.cleaned_data,
                        st.session_state.date_col,
                        st.session_state.value_col,
                        st.session_state.params if model == "prophet" else {},
                        model_type=model,
                        test_size=st.session_state.test_size
                    )
                    
                    fit_status = fit_result.get("status")
                    is_fit_success = fit_status == "success" or (isinstance(fit_status, list) and len(fit_status) > 0 and fit_status[0] == "success")
                    
                    if is_fit_success:
                        forecast_result = st.session_state.prophet_client.forecast(10, model_type=model)
                        forecast_status = forecast_result.get("status")
                        is_forecast_success = forecast_status == "success" or (isinstance(forecast_status, list) and len(forecast_status) > 0 and forecast_status[0] == "success")
                        
                        if is_forecast_success:
                            metrics_result = st.session_state.prophet_client.get_metrics(model_type=model)
                            metrics_status = metrics_result.get("status")
                            is_metrics_success = metrics_status == "success" or (isinstance(metrics_status, list) and len(metrics_status) > 0 and metrics_status[0] == "success")
                            
                            if is_metrics_success:
                                metrics_raw = metrics_result["metrics"]
                                all_metrics[model] = {
                                    'rmse': float(metrics_raw['rmse'][0] if isinstance(metrics_raw['rmse'], list) else metrics_raw['rmse']),
                                    'mae': float(metrics_raw['mae'][0] if isinstance(metrics_raw['mae'], list) else metrics_raw['mae']),
                                    'mape': float(metrics_raw['mape'][0] if isinstance(metrics_raw['mape'], list) else metrics_raw['mape'])
                                }
                                status_text.success(f"✓ {model.upper()} completed")
                            else:
                                errors.append(f"{model.upper()}: Metrics failed")
                        else:
                            errors.append(f"{model.upper()}: Forecast failed")
                    else:
                        errors.append(f"{model.upper()}: Training failed")
                        
                except Exception as e:
                    errors.append(f"{model.upper()}: {str(e)}")
            
            progress_bar.progress(1.0)
            status_text.empty()
            
            if all_metrics:
                st.session_state.comparison_data = all_metrics
                st.success(f"✓ Compared {len(all_metrics)} models!")
                
                if errors:
                    with st.expander("⚠ Errors"):
                        for error in errors:
                            st.warning(error)
            else:
                st.error("No models succeeded")
                for error in errors:
                    st.warning(error)
                    
        except Exception as e:
            st.error(f"Error: {str(e)}")
    
    # Display comparison
    if st.session_state.comparison_data:
        all_metrics = st.session_state.comparison_data
        
        st.markdown("---")
        st.markdown("### 📊 Comparison Results")
        
        comparison_df = pd.DataFrame(all_metrics).T
        comparison_df.index.name = "Model"
        comparison_df = comparison_df.reset_index()
        comparison_df["Model"] = comparison_df["Model"].str.upper()
        
        st.dataframe(
            comparison_df.style.highlight_min(subset=['rmse', 'mae', 'mape'], axis=0, color='lightgreen'),
            use_container_width=True
        )
        
        # Best models
        best_rmse = comparison_df.loc[comparison_df['rmse'].idxmin(), 'Model']
        best_mae = comparison_df.loc[comparison_df['mae'].idxmin(), 'Model']
        best_mape = comparison_df.loc[comparison_df['mape'].idxmin(), 'Model']
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.success(f"**Best by RMSE**\n\n{best_rmse}")
        with col2:
            st.success(f"**Best by MAE**\n\n{best_mae}")
        with col3:
            st.success(f"**Best by MAPE**\n\n{best_mape}")
        
        # Chart
        if len(comparison_df) > 1:
            fig = go.Figure()
            models_list = comparison_df['Model'].tolist()
            
            fig.add_trace(go.Bar(name='RMSE', x=models_list, y=comparison_df['rmse'].tolist(), marker_color='#1f77b4'))
            fig.add_trace(go.Bar(name='MAE', x=models_list, y=comparison_df['mae'].tolist(), marker_color='#ff7f0e'))
            fig.add_trace(go.Bar(name='MAPE', x=models_list, y=comparison_df['mape'].tolist(), marker_color='#2ca02c'))
            
            fig.update_layout(
                title="Model Performance Comparison",
                barmode='group',
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            overall_best = comparison_df.loc[comparison_df['rmse'].idxmin(), 'Model']
            st.markdown(f"## 🏆 **Winner: {overall_best}**")

# -------------------------------------------------
# 11. EXPORT
# -------------------------------------------------
if st.session_state.forecast_generated:
    st.markdown('<p class="sub-header">11. Export Results 📦</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📥 Export Forecast CSV", use_container_width=True):
            path = export_manager.export_forecast_csv(st.session_state.forecast_data)
            with open(path, "rb") as f:
                st.download_button("Download CSV", f, file_name="forecast.csv")
    
    with col2:
        if st.session_state.metrics_data and st.button("📥 Export Metrics Report", use_container_width=True):
            # Create metrics report
            report_data = {
                'Model': [st.session_state.model_type.upper()],
                'RMSE': [st.session_state.metrics_data['rmse']],
                'MAE': [st.session_state.metrics_data['mae']],
                'MAPE': [st.session_state.metrics_data['mape']],
                'Confidence': [calculate_confidence_score(
                    st.session_state.metrics_data['mape'],
                    st.session_state.metrics_data['rmse'],
                    st.session_state.cleaned_data[st.session_state.value_col].std()
                )]
            }
            report_df = pd.DataFrame(report_data)
            path = export_manager.export_metrics_csv(report_data)
            with open(path, "rb") as f:
                st.download_button("Download Metrics", f, file_name="metrics_report.csv")