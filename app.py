import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta
import numpy as np

# Page config
st.set_page_config(
    page_title="Energy Consumption Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">⚡ Energy Consumption Forecasting</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">PJM Interconnection - Hourly Energy Demand Prediction</p>', unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return pickle.load(open("prophet_model.pkl", "rb"))

model = load_model()

# Initialize session state
if 'forecast_periods' not in st.session_state:
    st.session_state.forecast_periods = 24

# Sidebar
with st.sidebar:
    st.header("⚙️ Forecast Settings")
    
    # Quick select buttons
    st.subheader("Quick Select")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("1 Day", use_container_width=True):
            st.session_state.forecast_periods = 24
        if st.button("3 Days", use_container_width=True):
            st.session_state.forecast_periods = 72
    with col2:
        if st.button("2 Days", use_container_width=True):
            st.session_state.forecast_periods = 48
        if st.button("1 Week", use_container_width=True):
            st.session_state.forecast_periods = 168
    
    st.markdown("---")
    
    forecast_periods = st.slider(
        "Forecast Horizon (hours)",
        min_value=1,
        max_value=168,
        value=st.session_state.forecast_periods,
        key='slider',
        help="Select how many hours ahead to forecast (max 1 week)"
    )
    
    # Update session state from slider
    st.session_state.forecast_periods = forecast_periods
    
    st.markdown("---")
    
    # Info section
    st.subheader("ℹ️ About")
    st.info(
        "This app uses Facebook Prophet to forecast hourly energy consumption "
        "for the PJM region based on historical data from 2002-2018."
    )
    
    show_components = st.checkbox("Show Forecast Components", value=False)
    show_uncertainty = st.checkbox("Show Uncertainty Interval", value=True)

# Main content
generate_forecast = st.button("🔮 Generate Forecast", type="primary", use_container_width=True)

if generate_forecast:
    with st.spinner("Generating forecast..."):
        # Generate forecast
        future = model.make_future_dataframe(periods=forecast_periods, freq='H')
        forecast = model.predict(future)
        forecast_result = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(forecast_periods)
        
        # Calculate statistics
        avg_forecast = forecast_result['yhat'].mean()
        max_forecast = forecast_result['yhat'].max()
        min_forecast = forecast_result['yhat'].min()
        total_energy = forecast_result['yhat'].sum()
        
        # Display metrics
        st.subheader("📊 Forecast Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Average Demand", f"{avg_forecast:.0f} MW")
        with col2:
            st.metric("Peak Demand", f"{max_forecast:.0f} MW")
        with col3:
            st.metric("Minimum Demand", f"{min_forecast:.0f} MW")
        with col4:
            st.metric("Total Energy", f"{total_energy/1000:.1f} GWh")
        
        st.markdown("---")
        
        # Interactive plot
        st.subheader("📈 Forecast Visualization")
        
        fig = go.Figure()
        
        # Add forecast line
        fig.add_trace(go.Scatter(
            x=forecast_result['ds'],
            y=forecast_result['yhat'],
            mode='lines',
            name='Forecast',
            line=dict(color='#1f77b4', width=2)
        ))
        
        # Add uncertainty interval
        if show_uncertainty:
            fig.add_trace(go.Scatter(
                x=forecast_result['ds'],
                y=forecast_result['yhat_upper'],
                mode='lines',
                name='Upper Bound',
                line=dict(width=0),
                showlegend=False
            ))
            fig.add_trace(go.Scatter(
                x=forecast_result['ds'],
                y=forecast_result['yhat_lower'],
                mode='lines',
                name='Lower Bound',
                line=dict(width=0),
                fillcolor='rgba(31, 119, 180, 0.2)',
                fill='tonexty',
                showlegend=True
            ))
        
        fig.update_layout(
            title=f"Energy Consumption Forecast - Next {forecast_periods} Hours",
            xaxis_title="Date & Time",
            yaxis_title="Energy Consumption (MW)",
            hovermode='x unified',
            height=500,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Forecast components
        if show_components:
            st.subheader("🔍 Forecast Components")
            fig_components = model.plot_components(forecast)
            st.pyplot(fig_components)
        
        # Data table
        st.subheader("📋 Detailed Forecast Data")
        
        # Format the dataframe
        display_df = forecast_result.copy()
        display_df.columns = ['Date & Time', 'Forecast (MW)', 'Lower Bound (MW)', 'Upper Bound (MW)']
        display_df['Date & Time'] = pd.to_datetime(display_df['Date & Time']).dt.strftime('%Y-%m-%d %H:%M')
        display_df['Forecast (MW)'] = display_df['Forecast (MW)'].round(0).astype(int)
        display_df['Lower Bound (MW)'] = display_df['Lower Bound (MW)'].round(0).astype(int)
        display_df['Upper Bound (MW)'] = display_df['Upper Bound (MW)'].round(0).astype(int)
        
        st.dataframe(display_df, use_container_width=True, height=400)
        
        # Download button
        csv = display_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Forecast as CSV",
            data=csv,
            file_name=f"energy_forecast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

else:
    # Welcome message
    st.info("👆 Configure your forecast settings in the sidebar and click 'Generate Forecast' to begin")
    
    # Display sample information
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Model Features")
        st.markdown("""
        - **Time Series Model**: Facebook Prophet
        - **Forecast Horizon**: Up to 1 week (168 hours)
        - **Temporal Resolution**: Hourly predictions
        - **Uncertainty Intervals**: 95% confidence bands
        - **Seasonality**: Captures daily, weekly, and yearly patterns
        """)
    
    with col2:
        st.subheader("📍 Data Source")
        st.markdown("""
        - **Region**: PJM Interconnection
        - **Coverage**: Pennsylvania, New Jersey, Maryland
        - **Training Period**: 2002 - 2018
        - **Data Points**: 143,000+ hourly observations
        - **Target Variable**: Energy consumption in Megawatts (MW)
        """)
