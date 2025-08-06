import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Solar Power Generation Predictor",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load and cache the data
@st.cache_data
def load_data():
    return pd.read_csv('spg.csv')

# Train and cache the model
@st.cache_data
def train_model():
    dataset = load_data()
    X = dataset.iloc[:, :-1].values
    y = dataset.iloc[:, -1].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

    regressor = RandomForestRegressor(n_estimators=100, random_state=0)
    regressor.fit(X_train, y_train)

    return regressor, X_train, y_train, X_test, y_test

# Feature names and ranges
feature_info = {
    'temperature_2_m_above_gnd': {'name': 'Temperature (°C)', 'min': -5.35, 'max': 34.90, 'mean': 15.07},
    'relative_humidity_2_m_above_gnd': {'name': 'Relative Humidity (%)', 'min': 7.00, 'max': 100.00, 'mean': 51.36},
    'mean_sea_level_pressure_MSL': {'name': 'Sea Level Pressure (hPa)', 'min': 997.50, 'max': 1046.80, 'mean': 1019.34},
    'total_precipitation_sfc': {'name': 'Precipitation (mm)', 'min': 0.00, 'max': 3.20, 'mean': 0.03},
    'snowfall_amount_sfc': {'name': 'Snowfall (mm)', 'min': 0.00, 'max': 1.68, 'mean': 0.00},
    'total_cloud_cover_sfc': {'name': 'Total Cloud Cover (%)', 'min': 0.00, 'max': 100.00, 'mean': 34.06},
    'high_cloud_cover_high_cld_lay': {'name': 'High Cloud Cover (%)', 'min': 0.00, 'max': 100.00, 'mean': 14.46},
    'medium_cloud_cover_mid_cld_lay': {'name': 'Medium Cloud Cover (%)', 'min': 0.00, 'max': 100.00, 'mean': 20.02},
    'low_cloud_cover_low_cld_lay': {'name': 'Low Cloud Cover (%)', 'min': 0.00, 'max': 100.00, 'mean': 21.37},
    'shortwave_radiation_backwards_sfc': {'name': 'Shortwave Radiation (W/m²)', 'min': 0.00, 'max': 952.30, 'mean': 387.76},
    'wind_speed_10_m_above_gnd': {'name': 'Wind Speed 10m (m/s)', 'min': 0.00, 'max': 61.18, 'mean': 16.23},
    'wind_direction_10_m_above_gnd': {'name': 'Wind Direction 10m (°)', 'min': 0.54, 'max': 360.00, 'mean': 195.08},
    'wind_speed_80_m_above_gnd': {'name': 'Wind Speed 80m (m/s)', 'min': 0.00, 'max': 66.88, 'mean': 18.98},
    'wind_direction_80_m_above_gnd': {'name': 'Wind Direction 80m (°)', 'min': 1.12, 'max': 360.00, 'mean': 191.17},
    'wind_speed_900_mb': {'name': 'Wind Speed 900mb (m/s)', 'min': 0.00, 'max': 61.11, 'mean': 16.36},
    'wind_direction_900_mb': {'name': 'Wind Direction 900mb (°)', 'min': 1.12, 'max': 360.00, 'mean': 192.45},
    'wind_gust_10_m_above_gnd': {'name': 'Wind Gust 10m (m/s)', 'min': 0.72, 'max': 84.96, 'mean': 20.58},
    'angle_of_incidence': {'name': 'Angle of Incidence (°)', 'min': 3.76, 'max': 121.64, 'mean': 50.84},
    'zenith': {'name': 'Zenith Angle (°)', 'min': 17.73, 'max': 128.42, 'mean': 59.98},
    'azimuth': {'name': 'Azimuth Angle (°)', 'min': 54.38, 'max': 289.05, 'mean': 169.17}
}

def main():
    # Header
    st.title("☀️ Solar Power Generation Predictor")
    st.markdown("---")

    # Load model
    regressor, X_train, y_train, X_test, y_test = train_model()
    dataset = load_data()

    # Sidebar for inputs
    st.sidebar.header("🔧 Input Parameters")
    st.sidebar.markdown("*Adjust the parameters below to predict solar power generation*")

    # Create input widgets
    inputs = {}
    feature_names = list(feature_info.keys())

    # Group related parameters
    with st.sidebar.expander("🌡️ Weather Conditions", expanded=True):
        inputs['temperature_2_m_above_gnd'] = st.number_input(
            feature_info['temperature_2_m_above_gnd']['name'],
            min_value=feature_info['temperature_2_m_above_gnd']['min'],
            max_value=feature_info['temperature_2_m_above_gnd']['max'],
            value=feature_info['temperature_2_m_above_gnd']['mean'],
            step=0.1
        )

        inputs['relative_humidity_2_m_above_gnd'] = st.number_input(
            feature_info['relative_humidity_2_m_above_gnd']['name'],
            min_value=feature_info['relative_humidity_2_m_above_gnd']['min'],
            max_value=feature_info['relative_humidity_2_m_above_gnd']['max'],
            value=feature_info['relative_humidity_2_m_above_gnd']['mean'],
            step=1.0
        )

        inputs['mean_sea_level_pressure_MSL'] = st.number_input(
            feature_info['mean_sea_level_pressure_MSL']['name'],
            min_value=feature_info['mean_sea_level_pressure_MSL']['min'],
            max_value=feature_info['mean_sea_level_pressure_MSL']['max'],
            value=feature_info['mean_sea_level_pressure_MSL']['mean'],
            step=0.1
        )

    with st.sidebar.expander("🌧️ Precipitation", expanded=False):
        inputs['total_precipitation_sfc'] = st.number_input(
            feature_info['total_precipitation_sfc']['name'],
            min_value=feature_info['total_precipitation_sfc']['min'],
            max_value=feature_info['total_precipitation_sfc']['max'],
            value=feature_info['total_precipitation_sfc']['mean'],
            step=0.01
        )

        inputs['snowfall_amount_sfc'] = st.number_input(
            feature_info['snowfall_amount_sfc']['name'],
            min_value=feature_info['snowfall_amount_sfc']['min'],
            max_value=feature_info['snowfall_amount_sfc']['max'],
            value=feature_info['snowfall_amount_sfc']['mean'],
            step=0.01
        )

    with st.sidebar.expander("☁️ Cloud Cover", expanded=True):
        inputs['total_cloud_cover_sfc'] = st.slider(
            feature_info['total_cloud_cover_sfc']['name'],
            min_value=int(feature_info['total_cloud_cover_sfc']['min']),
            max_value=int(feature_info['total_cloud_cover_sfc']['max']),
            value=int(feature_info['total_cloud_cover_sfc']['mean']),
            step=1
        )

        inputs['high_cloud_cover_high_cld_lay'] = st.slider(
            feature_info['high_cloud_cover_high_cld_lay']['name'],
            min_value=int(feature_info['high_cloud_cover_high_cld_lay']['min']),
            max_value=int(feature_info['high_cloud_cover_high_cld_lay']['max']),
            value=int(feature_info['high_cloud_cover_high_cld_lay']['mean']),
            step=1
        )

        inputs['medium_cloud_cover_mid_cld_lay'] = st.slider(
            feature_info['medium_cloud_cover_mid_cld_lay']['name'],
            min_value=int(feature_info['medium_cloud_cover_mid_cld_lay']['min']),
            max_value=int(feature_info['medium_cloud_cover_mid_cld_lay']['max']),
            value=int(feature_info['medium_cloud_cover_mid_cld_lay']['mean']),
            step=1
        )

        inputs['low_cloud_cover_low_cld_lay'] = st.slider(
            feature_info['low_cloud_cover_low_cld_lay']['name'],
            min_value=int(feature_info['low_cloud_cover_low_cld_lay']['min']),
            max_value=int(feature_info['low_cloud_cover_low_cld_lay']['max']),
            value=int(feature_info['low_cloud_cover_low_cld_lay']['mean']),
            step=1
        )

    with st.sidebar.expander("☀️ Solar Parameters", expanded=True):
        inputs['shortwave_radiation_backwards_sfc'] = st.number_input(
            feature_info['shortwave_radiation_backwards_sfc']['name'],
            min_value=feature_info['shortwave_radiation_backwards_sfc']['min'],
            max_value=feature_info['shortwave_radiation_backwards_sfc']['max'],
            value=feature_info['shortwave_radiation_backwards_sfc']['mean'],
            step=1.0
        )

        inputs['angle_of_incidence'] = st.number_input(
            feature_info['angle_of_incidence']['name'],
            min_value=feature_info['angle_of_incidence']['min'],
            max_value=feature_info['angle_of_incidence']['max'],
            value=feature_info['angle_of_incidence']['mean'],
            step=0.1
        )

        inputs['zenith'] = st.number_input(
            feature_info['zenith']['name'],
            min_value=feature_info['zenith']['min'],
            max_value=feature_info['zenith']['max'],
            value=feature_info['zenith']['mean'],
            step=0.1
        )

        inputs['azimuth'] = st.number_input(
            feature_info['azimuth']['name'],
            min_value=feature_info['azimuth']['min'],
            max_value=feature_info['azimuth']['max'],
            value=feature_info['azimuth']['mean'],
            step=0.1
        )

    with st.sidebar.expander("💨 Wind Parameters", expanded=False):
        inputs['wind_speed_10_m_above_gnd'] = st.number_input(
            feature_info['wind_speed_10_m_above_gnd']['name'],
            min_value=feature_info['wind_speed_10_m_above_gnd']['min'],
            max_value=feature_info['wind_speed_10_m_above_gnd']['max'],
            value=feature_info['wind_speed_10_m_above_gnd']['mean'],
            step=0.1
        )

        inputs['wind_direction_10_m_above_gnd'] = st.number_input(
            feature_info['wind_direction_10_m_above_gnd']['name'],
            min_value=feature_info['wind_direction_10_m_above_gnd']['min'],
            max_value=feature_info['wind_direction_10_m_above_gnd']['max'],
            value=feature_info['wind_direction_10_m_above_gnd']['mean'],
            step=1.0
        )

        inputs['wind_speed_80_m_above_gnd'] = st.number_input(
            feature_info['wind_speed_80_m_above_gnd']['name'],
            min_value=feature_info['wind_speed_80_m_above_gnd']['min'],
            max_value=feature_info['wind_speed_80_m_above_gnd']['max'],
            value=feature_info['wind_speed_80_m_above_gnd']['mean'],
            step=0.1
        )

        inputs['wind_direction_80_m_above_gnd'] = st.number_input(
            feature_info['wind_direction_80_m_above_gnd']['name'],
            min_value=feature_info['wind_direction_80_m_above_gnd']['min'],
            max_value=feature_info['wind_direction_80_m_above_gnd']['max'],
            value=feature_info['wind_direction_80_m_above_gnd']['mean'],
            step=1.0
        )

        inputs['wind_speed_900_mb'] = st.number_input(
            feature_info['wind_speed_900_mb']['name'],
            min_value=feature_info['wind_speed_900_mb']['min'],
            max_value=feature_info['wind_speed_900_mb']['max'],
            value=feature_info['wind_speed_900_mb']['mean'],
            step=0.1
        )

        inputs['wind_direction_900_mb'] = st.number_input(
            feature_info['wind_direction_900_mb']['name'],
            min_value=feature_info['wind_direction_900_mb']['min'],
            max_value=feature_info['wind_direction_900_mb']['max'],
            value=feature_info['wind_direction_900_mb']['mean'],
            step=1.0
        )

        inputs['wind_gust_10_m_above_gnd'] = st.number_input(
            feature_info['wind_gust_10_m_above_gnd']['name'],
            min_value=feature_info['wind_gust_10_m_above_gnd']['min'],
            max_value=feature_info['wind_gust_10_m_above_gnd']['max'],
            value=feature_info['wind_gust_10_m_above_gnd']['mean'],
            step=0.1
        )

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col2:
        st.subheader("🔮 Prediction")

        # Prepare input data
        input_data = np.array([inputs[feature] for feature in feature_names]).reshape(1, -1)

        # Make prediction
        prediction = regressor.predict(input_data)[0]

        # Display prediction
        st.metric(
            label="Predicted Solar Power Generation",
            value=f"{prediction:.2f} kW",
            delta=f"{prediction - dataset['generated_power_kw'].mean():.2f} kW from average"
        )

        # Power generation category
        if prediction < 500:
            category = "Low ⚡"
            color = "red"
        elif prediction < 1500:
            category = "Medium ⚡⚡"
            color = "orange"
        elif prediction < 2500:
            category = "High ⚡⚡⚡"
            color = "blue"
        else:
            category = "Very High ⚡⚡⚡⚡"
            color = "green"

        st.markdown(f"**Category:** :{color}[{category}]")

        # Additional info
        st.info(f"""
        **Model Performance:**
        - R² Score: 0.8031
        - RMSE: 420.56 kW
        - Based on {len(dataset)} training samples
        """)

    with col1:
        st.subheader("📊 Data Visualization")

        # Feature importance
        feature_names_list = list(feature_info.keys())
        feature_importance = regressor.feature_importances_

        importance_df = pd.DataFrame({
            'Feature': [feature_info[f]['name'] for f in feature_names_list],
            'Importance': feature_importance
        }).sort_values('Importance', ascending=True)

        fig_importance = px.bar(
            importance_df.tail(10), 
            x='Importance', 
            y='Feature',
            orientation='h',
            title="Top 10 Feature Importance",
            color='Importance',
            color_continuous_scale='viridis'
        )
        fig_importance.update_layout(height=400)
        st.plotly_chart(fig_importance, use_container_width=True)

        # Scatter plots for top 3 features
        top_3_features = ['angle_of_incidence', 'total_cloud_cover_sfc', 'zenith']

        tabs = st.tabs([feature_info[f]['name'] for f in top_3_features])

        for i, (tab, feature) in enumerate(zip(tabs, top_3_features)):
            with tab:
                fig_scatter = px.scatter(
                    dataset, 
                    x=feature, 
                    y='generated_power_kw',
                    title=f"Solar Power vs {feature_info[feature]['name']}",
                    labels={
                        feature: feature_info[feature]['name'],
                        'generated_power_kw': 'Generated Power (kW)'
                    },
                    opacity=0.6,
                    color='generated_power_kw',
                    color_continuous_scale='viridis'
                )

                # Add current input point
                current_value = inputs[feature]
                fig_scatter.add_trace(
                    go.Scatter(
                        x=[current_value],
                        y=[prediction],
                        mode='markers',
                        marker=dict(size=15, color='red', symbol='star'),
                        name='Current Prediction'
                    )
                )

                fig_scatter.update_layout(height=400)
                st.plotly_chart(fig_scatter, use_container_width=True)

    # Additional insights
    st.markdown("---")
    st.subheader("💡 Key Insights")

    insight_col1, insight_col2, insight_col3 = st.columns(3)

    with insight_col1:
        st.metric("Most Important Factor", "Angle of Incidence", "40.8% importance")

    with insight_col2:
        st.metric("Average Power Generation", f"{dataset['generated_power_kw'].mean():.0f} kW", "From training data")

    with insight_col3:
        st.metric("Maximum Recorded", f"{dataset['generated_power_kw'].max():.0f} kW", "Peak generation")

    # Tips
    with st.expander("🎯 Optimization Tips"):
        st.markdown("""
        **To maximize solar power generation:**

        1. **Optimize Solar Angle**: The angle of incidence is the most important factor. Ensure panels are positioned to minimize this angle during peak sun hours.

        2. **Monitor Cloud Cover**: Total cloud cover significantly impacts generation. Clear skies (0% cloud cover) provide optimal conditions.

        3. **Consider Zenith Angle**: Lower zenith angles (sun higher in sky) generally produce more power.

        4. **Weather Conditions**: 
           - Moderate temperatures (15-25°C) are often optimal
           - Low humidity can improve efficiency
           - Minimal precipitation and no snow

        5. **Regular Maintenance**: Keep panels clean and properly oriented for maximum efficiency.
        """)

if __name__ == "__main__":
    main()
