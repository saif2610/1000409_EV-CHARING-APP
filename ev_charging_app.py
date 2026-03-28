import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import MarkerCluster, HeatMap
from streamlit_folium import st_folium
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import IsolationForest
from scipy import stats
from mlxtend.frequent_patterns import apriori, association_rules
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="SmartCharging Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for stunning visuals
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700&family=Rajdhani:wght@300;400;600;700&display=swap');
    
    * {
        font-family: 'Rajdhani', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #00c6ff 0%, #0072ff 50%, #7c3aed 100%);
        padding: 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(0, 114, 255, 0.4);
        position: relative;
        overflow: hidden;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 60%);
        animation: pulse 3s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); opacity: 0.5; }
        50% { transform: scale(1.1); opacity: 0.8; }
    }
    
    .main-header h1 {
        color: white;
        font-size: 3rem;
        font-weight: 700;
        font-family: 'Orbitron', sans-serif;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        position: relative;
        z-index: 1;
    }
    
    .main-header p {
        color: rgba(255,255,255,0.95);
        font-size: 1.3rem;
        position: relative;
        z-index: 1;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid rgba(0, 198, 255, 0.3);
        box-shadow: 0 4px 20px rgba(0, 198, 255, 0.2);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(0, 198, 255, 0.4);
    }
    
    .insight-box {
        background: linear-gradient(135deg, #00c6ff 0%, #0072ff 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0, 198, 255, 0.3);
    }
    
    .warning-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(245, 87, 108, 0.3);
    }
    
    .success-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(56, 239, 125, 0.3);
    }
    
    .charging-box {
        background: linear-gradient(135deg, #7c3aed 0%, #a855f7 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3);
    }
    
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1rem;
        border-radius: 15px;
        border: 1px solid rgba(0, 198, 255, 0.3);
    }
    
    div[data-testid="stMetric"] label {
        color: rgba(0, 198, 255, 0.9) !important;
        font-weight: 600;
    }
    
    div[data-testid="stMetric"] > div > div {
        color: #00c6ff !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
        font-family: 'Orbitron', sans-serif;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 10px 10px 0 0;
        border: 1px solid rgba(0, 198, 255, 0.3);
        font-weight: 600;
        color: #00c6ff;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00c6ff 0%, #0072ff 100%);
        color: white !important;
        border: none;
    }
    
    h2 {
        color: #00c6ff;
        font-weight: 700 !important;
        font-family: 'Orbitron', sans-serif;
    }
    
    h3 {
        color: #7c3aed;
        font-weight: 600 !important;
    }
    
    h4 {
        color: #00c6ff;
        font-weight: 600 !important;
    }
    
    .sidebar-header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(135deg, #00c6ff 0%, #0072ff 100%);
        border-radius: 15px;
        margin-bottom: 1rem;
    }
    
    .sidebar-header img {
        border-radius: 50%;
        border: 3px solid white;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #1a1a2e;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #00c6ff 0%, #0072ff 100%);
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# GENERATE SYNTHETIC EV CHARGING DATA
# ═══════════════════════════════════════════════════════════════════
@st.cache_data
def generate_ev_data():
    np.random.seed(42)
    n_stations = 500
    
    # Generate station IDs
    station_ids = [f'EV{str(i).zfill(4)}' for i in range(1, n_stations + 1)]
    
    # Generate coordinates (focused on a region similar to California/Nevada)
    latitudes = np.random.uniform(32.5, 42.0, n_stations)
    longitudes = np.random.uniform(-124.0, -114.0, n_stations)
    
    # Charger types
    charger_types = np.random.choice(
        ['AC Level 1', 'AC Level 2', 'DC Fast'],
        n_stations,
        p=[0.15, 0.50, 0.35]
    )
    
    # Charging capacity based on charger type
    capacities = []
    for ct in charger_types:
        if ct == 'AC Level 1':
            capacities.append(np.random.uniform(1.4, 2.4))
        elif ct == 'AC Level 2':
            capacities.append(np.random.uniform(7.2, 19.2))
        else:
            capacities.append(np.random.uniform(50, 350))
    
    # Cost based on charger type and capacity
    costs = []
    for i, ct in enumerate(charger_types):
        if ct == 'AC Level 1':
            costs.append(round(np.random.uniform(0.08, 0.15), 2))
        elif ct == 'AC Level 2':
            costs.append(round(np.random.uniform(0.15, 0.30), 2))
        else:
            costs.append(round(np.random.uniform(0.25, 0.50), 2))
    
    # Station operators
    operators = np.random.choice(
        ['Tesla Supercharger', 'ChargePoint', 'EVgo', 'Electrify America', 'Blink Charging', 'Shell Recharge'],
        n_stations,
        p=[0.25, 0.25, 0.15, 0.15, 0.10, 0.10]
    )
    
    # Availability (0-100%)
    availability = np.random.uniform(60, 100, n_stations)
    
    # Distance to city center
    distances = np.random.exponential(15, n_stations)
    distances = np.clip(distances, 0.5, 50)
    
    # Usage stats (avg users per day) - correlated with charger type and distance
    usage_stats = []
    for i in range(n_stations):
        base_usage = 50
        if charger_types[i] == 'DC Fast':
            base_usage += 40
        elif charger_types[i] == 'AC Level 2':
            base_usage += 20
        
        # Closer to city = more usage
        distance_factor = max(0.3, 1 - distances[i] / 50)
        
        usage = base_usage * distance_factor * np.random.uniform(0.6, 1.4)
        usage_stats.append(round(usage, 1))
    
    # Connector types
    connector_types = []
    for ct in charger_types:
        if ct == 'AC Level 1':
            connector_types.append(np.random.choice(['J1772', 'NEMA 5-15'], p=[0.7, 0.3]))
        elif ct == 'AC Level 2':
            connector_types.append(np.random.choice(['J1772', 'Tesla', 'CCS'], p=[0.6, 0.25, 0.15]))
        else:
            connector_types.append(np.random.choice(['CCS', 'CHAdeMO', 'Tesla NACS'], p=[0.45, 0.25, 0.30]))
    
    # Installation years
    install_years = np.random.choice(range(2018, 2025), n_stations, p=[0.05, 0.08, 0.12, 0.15, 0.20, 0.22, 0.18])
    
    # Renewable energy source
    renewable = np.random.choice(['Solar', 'Wind', 'Grid Mix', 'None'], n_stations, p=[0.25, 0.10, 0.35, 0.30])
    
    # Reviews/Ratings
    ratings = np.random.uniform(2.5, 5.0, n_stations)
    # Better ratings for higher availability
    ratings = ratings + (availability - 80) * 0.03
    ratings = np.clip(ratings, 1.0, 5.0)
    
    # Parking spots
    parking_spots = np.random.choice([2, 4, 6, 8, 10, 12], n_stations, p=[0.15, 0.30, 0.25, 0.15, 0.10, 0.05])
    
    # Maintenance frequency (times per year)
    maintenance = np.random.poisson(4, n_stations)
    maintenance = np.clip(maintenance, 1, 12)
    
    # Peak hours usage (percentage of daily usage during peak hours 6-9 AM and 4-8 PM)
    peak_usage_pct = np.random.uniform(35, 65, n_stations)
    
    # Average charging duration (minutes)
    avg_duration = []
    for i in range(n_stations):
        if charger_types[i] == 'AC Level 1':
            avg_duration.append(np.random.uniform(480, 960))  # 8-16 hours
        elif charger_types[i] == 'AC Level 2':
            avg_duration.append(np.random.uniform(120, 360))  # 2-6 hours
        else:
            avg_duration.append(np.random.uniform(20, 90))  # 20-90 minutes
    
    # Create DataFrame
    df = pd.DataFrame({
        'Station_ID': station_ids,
        'Latitude': latitudes,
        'Longitude': longitudes,
        'Charger_Type': charger_types,
        'Charging_Capacity_kW': capacities,
        'Cost_USD_per_kWh': costs,
        'Availability_Percent': availability,
        'Distance_to_City_km': distances,
        'Avg_Users_Per_Day': usage_stats,
        'Station_Operator': operators,
        'Connector_Type': connector_types,
        'Installation_Year': install_years,
        'Renewable_Energy': renewable,
        'Rating': np.round(ratings, 1),
        'Parking_Spots': parking_spots,
        'Maintenance_Per_Year': maintenance,
        'Peak_Usage_Percent': peak_usage_pct,
        'Avg_Charging_Duration_Min': np.round(avg_duration, 0)
    })
    
    # Add some anomalies
    anomaly_indices = np.random.choice(n_stations, 15, replace=False)
    for idx in anomaly_indices:
        df.loc[idx, 'Avg_Users_Per_Day'] *= np.random.uniform(2.5, 4.0)  # Unusually high usage
        df.loc[idx, 'Maintenance_Per_Year'] = np.random.randint(15, 25)  # High maintenance
    
    # Add a few low-performing stations
    low_indices = np.random.choice([i for i in range(n_stations) if i not in anomaly_indices], 10, replace=False)
    for idx in low_indices:
        df.loc[idx, 'Avg_Users_Per_Day'] *= np.random.uniform(0.1, 0.3)  # Very low usage
        df.loc[idx, 'Rating'] = np.random.uniform(1.0, 2.5)
    
    return df

# ═══════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════
df = generate_ev_data()
data_loaded = True

# Encode categorical variables
df['Charger_Type_Encoded'] = df['Charger_Type'].map({'AC Level 1': 0, 'AC Level 2': 1, 'DC Fast': 2})
df['Renewable_Encoded'] = df['Renewable_Energy'].map({'None': 0, 'Grid Mix': 1, 'Wind': 2, 'Solar': 3})
df['Operator_Encoded'] = df['Station_Operator'].astype('category').cat.codes

# ═══════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <h2 style="color: white; margin: 0; font-family: 'Orbitron', sans-serif;">⚡ EV Analytics</h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🎛️ Control Panel")
    
    st.markdown(f"""
    **Network Stats:**
    - 🔌 {len(df):,} Charging Stations
    - 🏢 {df['Station_Operator'].nunique()} Operators
    - ⚡ {df['Charger_Type'].nunique()} Charger Types
    - 📍 Coverage: {df['Latitude'].max() - df['Latitude'].min():.1f}° lat
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ Analysis Settings")
    
    n_clusters = st.slider("Number of Clusters", 2, 8, 4)
    anomaly_rate = st.slider("Anomaly Sensitivity", 0.01, 0.10, 0.03)
    selected_charger = st.multiselect("Filter Charger Type", 
                                       df['Charger_Type'].unique().tolist(),
                                       default=df['Charger_Type'].unique().tolist())
    
    st.markdown("---")
    st.markdown("""
    ### 📌 Quick Tips
    - Use tabs to navigate analysis
    - Adjust filters in sidebar
    - Click map markers for details
    - Hover over charts for details
    """)

# Filter data based on selection
df_filtered = df[df['Charger_Type'].isin(selected_charger)]

# ═══════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ═══════════════════════════════════════════════════════════════════
if data_loaded:
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>⚡ SmartCharging Analytics</h1>
        <p>Uncovering EV Charging Behavior Patterns with AI-Powered Insights</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Key Metrics Row
    st.markdown("### 📈 Network Performance Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("🔌 Total Stations", f"{len(df_filtered):,}")
    with col2:
        avg_usage = df_filtered['Avg_Users_Per_Day'].mean()
        st.metric("👥 Avg Daily Users", f"{avg_usage:,.1f}")
    with col3:
        avg_avail = df_filtered['Availability_Percent'].mean()
        st.metric("✅ Avg Availability", f"{avg_avail:.1f}%")
    with col4:
        avg_rating = df_filtered['Rating'].mean()
        st.metric("⭐ Avg Rating", f"{avg_rating:.2f}/5")
    with col5:
        total_capacity = df_filtered['Charging_Capacity_kW'].sum()
        st.metric("⚡ Total Capacity", f"{total_capacity:,.0f} kW")
    
    st.markdown("---")
    
    # Main Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Overview", "🗺️ Station Map", "🎯 Clustering", 
        "🔗 Associations", "🚨 Anomalies", "💡 Recommendations"
    ])
    
    # ═════════════════════════════════════════════════════════════
    # TAB 1: OVERVIEW
    # ═════════════════════════════════════════════════════════════
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔌 Charger Type Distribution")
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Pie chart
            charger_counts = df_filtered['Charger_Type'].value_counts()
            colors = ['#00c6ff', '#0072ff', '#7c3aed']
            axes[0].pie(charger_counts, labels=charger_counts.index, autopct='%1.1f%%', 
                       colors=colors, explode=(0.05, 0.05, 0.05), shadow=True,
                       textprops={'fontsize': 10, 'fontweight': 'bold'})
            axes[0].set_title('Station Distribution by Charger Type', fontsize=12, fontweight='bold')
            
            # Bar chart - avg users
            charger_usage = df_filtered.groupby('Charger_Type')['Avg_Users_Per_Day'].mean()
            bars = axes[1].bar(charger_usage.index, charger_usage.values, color=colors, edgecolor='white', linewidth=2)
            axes[1].set_title('Avg Daily Users by Charger Type', fontsize=12, fontweight='bold')
            axes[1].set_ylabel('Avg Users/Day', fontsize=10)
            axes[1].tick_params(axis='x', rotation=15)
            for bar, val in zip(bars, charger_usage.values):
                axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                           f'{val:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            
            st.markdown("#### 💰 Cost Analysis by Operator")
            fig, ax = plt.subplots(figsize=(14, 6))
            operator_cost = df_filtered.groupby('Station_Operator')['Cost_USD_per_kWh'].mean().sort_values(ascending=False)
            colors_op = plt.cm.viridis(np.linspace(0, 1, len(operator_cost)))
            bars = ax.barh(range(len(operator_cost)), operator_cost.values, color=colors_op, edgecolor='white')
            ax.set_yticks(range(len(operator_cost)))
            ax.set_yticklabels(operator_cost.index, fontsize=9)
            ax.set_xlabel('Avg Cost ($/kWh)', fontsize=11)
            ax.set_title('Average Charging Cost by Operator', fontsize=12, fontweight='bold')
            for i, v in enumerate(operator_cost.values):
                ax.text(v + 0.005, i, f'${v:.3f}', va='center', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            st.markdown("#### 📊 Usage vs. Distance to City")
            fig, ax = plt.subplots(figsize=(14, 6))
            scatter = ax.scatter(df_filtered['Distance_to_City_km'], df_filtered['Avg_Users_Per_Day'],
                               c=df_filtered['Charger_Type_Encoded'], cmap='cool', alpha=0.6, s=60, edgecolors='white')
            ax.set_xlabel('Distance to City Center (km)', fontsize=11)
            ax.set_ylabel('Avg Users Per Day', fontsize=11)
            ax.set_title('Usage Pattern vs. Distance from City', fontsize=12, fontweight='bold')
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Charger Type (0=L1, 1=L2, 2=DC Fast)')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            
            st.markdown("#### ⭐ Rating Distribution")
            fig, ax = plt.subplots(figsize=(14, 6))
            sns.histplot(df_filtered['Rating'], bins=20, kde=True, color='#00c6ff', ax=ax, edgecolor='white')
            ax.axvline(df_filtered['Rating'].mean(), color='#f5576c', linestyle='--', linewidth=2, 
                      label=f'Mean: {df_filtered["Rating"].mean():.2f}')
            ax.set_xlabel('Rating (out of 5)', fontsize=11)
            ax.set_ylabel('Number of Stations', fontsize=11)
            ax.set_title('Station Rating Distribution', fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            plt.tight_layout()
            st.pyplot(fig)
        
        # Installation Growth
        st.markdown("#### 📈 Network Growth Over Time")
        fig, ax = plt.subplots(figsize=(16, 6))
        yearly_growth = df_filtered.groupby('Installation_Year').agg({
            'Station_ID': 'count',
            'Avg_Users_Per_Day': 'mean'
        }).reset_index()
        yearly_growth.columns = ['Year', 'Stations_Installed', 'Avg_Usage']
        
        ax.bar(yearly_growth['Year'], yearly_growth['Stations_Installed'], color='#00c6ff', 
               alpha=0.7, label='Stations Installed', edgecolor='white')
        ax2 = ax.twinx()
        ax2.plot(yearly_growth['Year'], yearly_growth['Avg_Usage'], 'o-', color='#f5576c', 
                linewidth=3, markersize=10, label='Avg Daily Users')
        ax.set_xlabel('Installation Year', fontsize=11)
        ax.set_ylabel('Stations Installed', fontsize=11, color='#00c6ff')
        ax2.set_ylabel('Avg Daily Users', fontsize=11, color='#f5576c')
        ax.set_title('EV Charging Network Growth Timeline', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', fontsize=10)
        ax2.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        
        # Correlation Heatmap
        st.markdown("#### 🔥 Feature Correlation Heatmap")
        numeric_cols = ['Charger_Type_Encoded', 'Charging_Capacity_kW', 'Cost_USD_per_kWh', 
                        'Availability_Percent', 'Distance_to_City_km', 'Avg_Users_Per_Day',
                        'Rating', 'Parking_Spots', 'Maintenance_Per_Year']
        fig, ax = plt.subplots(figsize=(14, 10))
        corr_matrix = df_filtered[numeric_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                    fmt='.2f', linewidths=0.5, ax=ax, annot_kws={'fontsize': 9})
        ax.set_title('Correlation Matrix of Station Features', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
    
    # ═════════════════════════════════════════════════════════════
    # TAB 2: STATION MAP
    # ═════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("#### 🗺️ Interactive Station Map")
        
        # Map type selector
        map_type = st.radio("Map View", ["Cluster View", "Heat Map", "Usage Intensity"], horizontal=True)
        
        # Create base map
        center_lat = df_filtered['Latitude'].mean()
        center_lon = df_filtered['Longitude'].mean()
        
        m = folium.Map(location=[center_lat, center_lon], zoom_start=6, 
                      tiles='cartodbpositron')
        
        if map_type == "Cluster View":
            marker_cluster = MarkerCluster().add_to(m)
            
            for idx, row in df_filtered.iterrows():
                color = {'AC Level 1': '#3498db', 'AC Level 2': '#2ecc71', 'DC Fast': '#e74c3c'}[row['Charger_Type']]
                
                popup_html = f"""
                <div style="font-family: Arial; width: 200px;">
                    <h4 style="color: #00c6ff; margin-bottom: 5px;">⚡ {row['Station_ID']}</h4>
                    <hr style="margin: 5px 0;">
                    <b>Type:</b> {row['Charger_Type']}<br>
                    <b>Operator:</b> {row['Station_Operator']}<br>
                    <b>Capacity:</b> {row['Charging_Capacity_kW']:.1f} kW<br>
                    <b>Cost:</b> ${row['Cost_USD_per_kWh']:.3f}/kWh<br>
                    <b>Daily Users:</b> {row['Avg_Users_Per_Day']:.0f}<br>
                    <b>Rating:</b> {row['Rating']:.1f} ⭐<br>
                    <b>Availability:</b> {row['Availability_Percent']:.0f}%
                </div>
                """
                
                folium.CircleMarker(
                    location=[row['Latitude'], row['Longitude']],
                    radius=8,
                    popup=folium.Popup(popup_html, max_width=250),
                    color='white',
                    fill=True,
                    fillColor=color,
                    fillOpacity=0.7,
                    weight=2
                ).add_to(marker_cluster)
            
            # Add legend
            legend_html = '''
            <div style="position: fixed; bottom: 50px; left: 50px; z-index: 1000; 
                        background: white; padding: 10px; border-radius: 10px; 
                        box-shadow: 0 0 10px rgba(0,0,0,0.2);">
                <h5 style="margin: 0 0 10px 0;">Charger Type</h5>
                <span style="color: #3498db;">●</span> AC Level 1<br>
                <span style="color: #2ecc71;">●</span> AC Level 2<br>
                <span style="color: #e74c3c;">●</span> DC Fast
            </div>
            '''
            m.get_root().html.add_child(folium.Element(legend_html))
        
        elif map_type == "Heat Map":
            heat_data = [[row['Latitude'], row['Longitude'], row['Avg_Users_Per_Day']] 
                        for idx, row in df_filtered.iterrows()]
            HeatMap(heat_data, radius=15, max_zoom=10).add_to(m)
        
        else:  # Usage Intensity
            for idx, row in df_filtered.iterrows():
                # Size based on usage
                radius = row['Avg_Users_Per_Day'] / 10
                color_intensity = row['Avg_Users_Per_Day'] / df_filtered['Avg_Users_Per_Day'].max()
                
                popup_html = f"""
                <div style="font-family: Arial; width: 180px;">
                    <h4 style="color: #00c6ff;">{row['Station_ID']}</h4>
                    <b>Daily Users:</b> {row['Avg_Users_Per_Day']:.0f}<br>
                    <b>Charger:</b> {row['Charger_Type']}
                </div>
                """
                
                folium.CircleMarker(
                    location=[row['Latitude'], row['Longitude']],
                    radius=max(5, min(radius, 20)),
                    popup=folium.Popup(popup_html, max_width=200),
                    color='white',
                    fill=True,
                    fillColor=plt.cm.YlOrRd(color_intensity),
                    fillOpacity=0.7,
                    weight=1
                ).add_to(m)
        
        st_folium(m, width=1200, height=600)
        
        # Station details table
        st.markdown("#### 📋 Station Summary Table")
        display_cols = ['Station_ID', 'Charger_Type', 'Station_Operator', 'Avg_Users_Per_Day', 
                        'Rating', 'Cost_USD_per_kWh', 'Availability_Percent', 'Renewable_Energy']
        st.dataframe(df_filtered[display_cols].head(20).style.background_gradient(cmap='Blues'), 
                    use_container_width=True)
    
    # ═════════════════════════════════════════════════════════════
    # TAB 3: CLUSTERING
    # ═════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("#### 🎯 Station Clustering Analysis")
        
        # Prepare features for clustering
        cluster_features = df_filtered[['Avg_Users_Per_Day', 'Charging_Capacity_kW', 
                                         'Cost_USD_per_kWh', 'Availability_Percent', 
                                         'Distance_to_City_km', 'Rating']].dropna()
        
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(cluster_features)
        
        # Clustering method selector
        cluster_method = st.radio("Clustering Algorithm", ["K-Means", "DBSCAN"], horizontal=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            if cluster_method == "K-Means":
                st.markdown("##### 📐 Elbow Method Analysis")
                inertias = []
                K_range = range(1, 11)
                for k in K_range:
                    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                    kmeans.fit(scaled_features)
                    inertias.append(kmeans.inertia_)
                
                fig, ax = plt.subplots(figsize=(12, 6))
                ax.plot(K_range, inertias, 'bo-', linewidth=2, markersize=12, color='#00c6ff')
                ax.axvline(n_clusters, color='#f5576c', linestyle='--', linewidth=2, 
                          label=f'Selected K={n_clusters}')
                ax.set_xlabel('Number of Clusters (K)', fontsize=11)
                ax.set_ylabel('Inertia', fontsize=11)
                ax.set_title('Elbow Method for Optimal K', fontsize=12, fontweight='bold')
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                
                # Apply K-Means
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                df_filtered['Cluster'] = kmeans.fit_predict(scaled_features)
            else:
                st.markdown("##### 📊 DBSCAN Parameters")
                eps = st.slider("EPS (Neighborhood Size)", 0.1, 2.0, 0.5, 0.1)
                min_samples = st.slider("Min Samples", 2, 10, 3)
                
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                df_filtered['Cluster'] = dbscan.fit_predict(scaled_features)
                n_clusters = len(set(df_filtered['Cluster'])) - (1 if -1 in df_filtered['Cluster'].values else 0)
                st.info(f"Detected {n_clusters} clusters (noise points labeled as -1)")
        
        with col2:
            st.markdown("##### 🎨 Cluster Visualization")
            fig, ax = plt.subplots(figsize=(12, 6))
            scatter = sns.scatterplot(x=cluster_features.iloc[:, 0], y=cluster_features.iloc[:, 2], 
                                       hue=df_filtered['Cluster'], palette='Set2', s=80, alpha=0.7, ax=ax)
            ax.set_xlabel('Avg Users Per Day', fontsize=11)
            ax.set_ylabel('Cost ($/kWh)', fontsize=11)
            ax.set_title(f'Station Clusters ({cluster_method})', fontsize=12, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
        
        # Cluster Summary
        st.markdown("##### 📊 Cluster Summary Statistics")
        cluster_summary = df_filtered.groupby('Cluster').agg({
            'Avg_Users_Per_Day': ['mean', 'count'],
            'Charging_Capacity_kW': 'mean',
            'Cost_USD_per_kWh': 'mean',
            'Rating': 'mean',
            'Charger_Type': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'N/A'
        }).round(2)
        cluster_summary.columns = ['Avg Users', 'Stations', 'Avg Capacity (kW)', 
                                   'Avg Cost ($)', 'Avg Rating', 'Top Charger Type']
        cluster_summary['% of Network'] = (cluster_summary['Stations'] / len(df_filtered) * 100).round(1)
        
        st.dataframe(cluster_summary.style.background_gradient(cmap='viridis'), use_container_width=True)
        
        # Cluster interpretation
        st.markdown("##### 💡 Cluster Interpretation")
        interpretations = []
        for i in sorted(df_filtered['Cluster'].unique()):
            cluster_data = df_filtered[df_filtered['Cluster'] == i]
            avg_users = cluster_data['Avg_Users_Per_Day'].mean()
            avg_capacity = cluster_data['Charging_Capacity_kW'].mean()
            
            if avg_users > df_filtered['Avg_Users_Per_Day'].quantile(0.75):
                label = "🔥 **High-Traffic Hubs**"
            elif avg_users > df_filtered['Avg_Users_Per_Day'].quantile(0.5):
                label = "⚡ **Moderate Usage Stations**"
            elif avg_capacity > 50:
                label = "🚀 **High-Speed Corridors**"
            else:
                label = "📍 **Local Community Chargers**"
            
            interpretations.append(f"**Cluster {i}:** {label} - {cluster_data.shape[0]} stations, Avg Users: {avg_users:.0f}/day")
        
        for interp in interpretations:
            st.markdown(f"- {interp}")
        
        # Cluster Map
        st.markdown("##### 🗺️ Geographic Cluster Distribution")
        center_lat = df_filtered['Latitude'].mean()
        center_lon = df_filtered['Longitude'].mean()
        
        m = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles='cartodbpositron')
        
        colors_list = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 'lightred', 'cadetblue']
        
        for idx, row in df_filtered.iterrows():
            if row['Cluster'] >= 0:
                color = colors_list[int(row['Cluster']) % len(colors_list)]
            else:
                color = 'gray'  # Noise points in DBSCAN
            
            folium.CircleMarker(
                location=[row['Latitude'], row['Longitude']],
                radius=6,
                color='white',
                fill=True,
                fillColor=color,
                fillOpacity=0.7,
                weight=1
            ).add_to(m)
        
        st_folium(m, width=1000, height=400)
    
    # ═════════════════════════════════════════════════════════════
    # TAB 4: ASSOCIATIONS
    # ═════════════════════════════════════════════════════════════
    with tab4:
        st.markdown("#### 🔗 Association Rule Mining for Station Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### 🎯 Feature Associations")
            
            # Prepare data for association rules
            assoc_df = df_filtered[['Charger_Type', 'Station_Operator', 'Renewable_Energy', 
                                    'Connector_Type']].copy()
            
            # Create binary features
            assoc_df['High_Usage'] = (df_filtered['Avg_Users_Per_Day'] > df_filtered['Avg_Users_Per_Day'].median()).astype(str)
            assoc_df['High_Rating'] = (df_filtered['Rating'] > 4.0).astype(str)
            assoc_df['Low_Cost'] = (df_filtered['Cost_USD_per_kWh'] < df_filtered['Cost_USD_per_kWh'].median()).astype(str)
            assoc_df['High_Availability'] = (df_filtered['Availability_Percent'] > 85).astype(str)
            
            # One-hot encode
            assoc_encoded = pd.get_dummies(assoc_df.astype(str))
            
            try:
                frequent_items = apriori(assoc_encoded, min_support=0.05, use_colnames=True)
                if len(frequent_items) > 0:
                    rules = association_rules(frequent_items, metric="lift", min_threshold=1.0,
                                             num_itemsets=len(frequent_items))
                    rules = rules[rules['lift'] >= 1.2].sort_values('lift', ascending=False)
                    
                    if len(rules) > 0:
                        st.markdown("###### 🏆 Top Discovered Rules")
                        for idx, row in rules.head(8).iterrows():
                            ant = ', '.join([x.split('_')[-1] for x in list(row['antecedents'])[:2]])
                            con = ', '.join([x.split('_')[-1] for x in list(row['consequents'])[:2]])
                            
                            st.markdown(f"""
                            <div class="insight-box">
                                <b>📦 {ant}</b><br>
                                <span style="font-size: 1.5rem;">→</span> <b>🛒 {con}</b><br>
                                <small>Lift: {row['lift']:.2f} | Confidence: {row['confidence']:.2%} | Support: {row['support']:.2%}</small>
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.info("No strong association rules found with current settings.")
                else:
                    st.info("No frequent itemsets found.")
            except Exception as e:
                st.warning(f"Association analysis: {str(e)}")
        
        with col2:
            st.markdown("##### 📊 Feature Combinations")
            
            # Charger Type vs Renewable Energy
            fig, ax = plt.subplots(figsize=(12, 6))
            cross_tab = pd.crosstab(df_filtered['Charger_Type'], df_filtered['Renewable_Energy'])
            cross_tab.plot(kind='bar', stacked=True, ax=ax, colormap='viridis', edgecolor='white')
            ax.set_xlabel('Charger Type', fontsize=11)
            ax.set_ylabel('Number of Stations', fontsize=11)
            ax.set_title('Charger Type vs Renewable Energy Source', fontsize=12, fontweight='bold')
            ax.legend(title='Energy Source', fontsize=9)
            plt.xticks(rotation=15)
            plt.tight_layout()
            st.pyplot(fig)
            
            st.markdown("##### 🏢 Operator vs Charger Type")
            fig, ax = plt.subplots(figsize=(12, 6))
            op_charger = pd.crosstab(df_filtered['Station_Operator'], df_filtered['Charger_Type'])
            op_charger.plot(kind='barh', stacked=True, ax=ax, colormap='cool', edgecolor='white')
            ax.set_xlabel('Number of Stations', fontsize=11)
            ax.set_ylabel('Operator', fontsize=11)
            ax.set_title('Station Distribution by Operator and Charger Type', fontsize=12, fontweight='bold')
            ax.legend(title='Charger Type', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
        
        # Usage patterns
        st.markdown("##### ⏰ Usage Pattern Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(12, 6))
            sns.boxplot(x='Charger_Type', y='Avg_Users_Per_Day', data=df_filtered, 
                       palette='Set2', ax=ax)
            ax.set_xlabel('Charger Type', fontsize=11)
            ax.set_ylabel('Avg Users Per Day', fontsize=11)
            ax.set_title('Usage Distribution by Charger Type', fontsize=12, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(12, 6))
            sns.scatterplot(x='Peak_Usage_Percent', y='Avg_Users_Per_Day', 
                           hue='Charger_Type', data=df_filtered, palette='Set2', 
                           s=80, alpha=0.7, ax=ax)
            ax.set_xlabel('Peak Usage Percentage (%)', fontsize=11)
            ax.set_ylabel('Avg Users Per Day', fontsize=11)
            ax.set_title('Peak Usage vs Daily Users', fontsize=12, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
    
    # ═════════════════════════════════════════════════════════════
    # TAB 5: ANOMALY DETECTION
    # ═════════════════════════════════════════════════════════════
    with tab5:
        st.markdown("#### 🚨 Anomaly Detection in Charging Patterns")
        
        # Isolation Forest
        iso = IsolationForest(contamination=anomaly_rate, random_state=42)
        anomaly_features = df_filtered[['Avg_Users_Per_Day', 'Charging_Capacity_kW', 
                                         'Cost_USD_per_kWh', 'Maintenance_Per_Year']].dropna()
        df_filtered['Anomaly'] = iso.fit_predict(anomaly_features)
        df_filtered['Anomaly'] = df_filtered['Anomaly'].map({1: 0, -1: 1})
        
        anomalies = df_filtered[df_filtered['Anomaly'] == 1]
        normal = df_filtered[df_filtered['Anomaly'] == 0]
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🚨 Anomalies Found", f"{len(anomalies):,}")
        with col2:
            if len(anomalies) > 0:
                st.metric("👥 Anomaly Avg Users", f"{anomalies['Avg_Users_Per_Day'].mean():.0f}/day")
            else:
                st.metric("👥 Anomaly Avg Users", "N/A")
        with col3:
            st.metric("📊 Detection Rate", f"{len(anomalies)/len(df_filtered)*100:.1f}%")
        with col4:
            if len(anomalies) > 0:
                st.metric("🔧 Avg Maintenance", f"{anomalies['Maintenance_Per_Year'].mean():.1f}/yr")
            else:
                st.metric("🔧 Avg Maintenance", "N/A")
        
        # Visualization
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### 🔍 Anomaly Detection Visualization")
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.scatter(normal.index, normal['Avg_Users_Per_Day'], 
                      c='#00c6ff', alpha=0.4, s=40, label='Normal Stations')
            if len(anomalies) > 0:
                ax.scatter(anomalies.index, anomalies['Avg_Users_Per_Day'], 
                          c='#f5576c', alpha=0.9, s=100, label='Anomalies', marker='X', edgecolors='white')
            ax.axhline(df_filtered['Avg_Users_Per_Day'].mean() + 2*df_filtered['Avg_Users_Per_Day'].std(), 
                      color='orange', linestyle='--', linewidth=2, label='Threshold (+2σ)')
            ax.set_xlabel('Station Index', fontsize=11)
            ax.set_ylabel('Avg Users Per Day', fontsize=11)
            ax.set_title('Anomaly Detection Results', fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            st.markdown("##### 📊 Usage Distribution with Anomalies")
            fig, ax = plt.subplots(figsize=(14, 6))
            sns.histplot(df_filtered['Avg_Users_Per_Day'], bins=30, color='#00c6ff', 
                        alpha=0.5, label='All Stations', ax=ax)
            if len(anomalies) > 0:
                sns.histplot(anomalies['Avg_Users_Per_Day'], bins=15, color='#f5576c', 
                            label='Anomalies', ax=ax)
            ax.set_xlabel('Avg Users Per Day', fontsize=11)
            ax.set_title('Usage Distribution with Anomalies Highlighted', fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            plt.tight_layout()
            st.pyplot(fig)
        
        # Anomaly details
        if len(anomalies) > 0:
            st.markdown("##### 📋 Top Anomalous Stations")
            anomaly_display = anomalies[['Station_ID', 'Charger_Type', 'Station_Operator', 
                                         'Avg_Users_Per_Day', 'Rating', 'Maintenance_Per_Year',
                                         'Distance_to_City_km']].sort_values('Avg_Users_Per_Day', ascending=False)
            st.dataframe(anomaly_display.style.background_gradient(cmap='Reds', subset=['Avg_Users_Per_Day']),
                        use_container_width=True)
            
            # Anomaly demographics
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### 🔌 Anomalies by Charger Type")
                fig, ax = plt.subplots(figsize=(10, 6))
                anom_charger = anomalies['Charger_Type'].value_counts()
                colors = ['#00c6ff', '#0072ff', '#7c3aed']
                ax.pie(anom_charger, labels=anom_charger.index, autopct='%1.1f%%', 
                      colors=colors[:len(anom_charger)], explode=[0.05]*len(anom_charger))
                ax.set_title('Anomaly Distribution by Charger Type', fontsize=12, fontweight='bold')
                st.pyplot(fig)
            
            with col2:
                st.markdown("##### 🏢 Anomalies by Operator")
                fig, ax = plt.subplots(figsize=(12, 6))
                sns.countplot(y='Station_Operator', data=anomalies, palette='Reds', ax=ax)
                ax.set_xlabel('Number of Anomalies', fontsize=11)
                ax.set_ylabel('Operator', fontsize=11)
                ax.set_title('Anomaly Distribution by Operator', fontsize=12, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
        else:
            st.info("No anomalies detected with current sensitivity settings.")
    
    # ═════════════════════════════════════════════════════════════
    # TAB 6: RECOMMENDATIONS
    # ═════════════════════════════════════════════════════════════
    with tab6:
        st.markdown("#### 💡 AI-Powered Strategic Recommendations")
        
        # Calculate key insights
        top_charger = df_filtered.groupby('Charger_Type')['Avg_Users_Per_Day'].mean().idxmax()
        top_charger_val = df_filtered.groupby('Charger_Type')['Avg_Users_Per_Day'].mean().max()
        top_operator = df_filtered.groupby('Station_Operator')['Rating'].mean().idxmax()
        top_operator_rating = df_filtered.groupby('Station_Operator')['Rating'].mean().max()
        best_value = df_filtered.loc[(df_filtered['Rating'] > 4.0) & (df_filtered['Cost_USD_per_kWh'] < df_filtered['Cost_USD_per_kWh'].median())]
        
        st.markdown(f"""
        <div class="success-box">
            <h3>🎯 Key Network Insights</h3>
            <ul style="font-size: 1.1rem;">
                <li><b>Highest Usage Charger:</b> {top_charger} ({top_charger_val:.0f} avg users/day)</li>
                <li><b>Top-Rated Operator:</b> {top_operator} ({top_operator_rating:.2f}★ average)</li>
                <li><b>Best Value Stations:</b> {len(best_value)} stations with 4+ rating & below-median cost</li>
                <li><b>DC Fast Penetration:</b> {(df_filtered['Charger_Type'] == 'DC Fast').sum()/len(df_filtered)*100:.1f}% of network</li>
                <li><b>Renewable Adoption:</b> {(df_filtered['Renewable_Energy'] != 'None').sum()/len(df_filtered)*100:.1f}% use green energy</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("#### 🚀 Strategic Recommendations")
        
        recs = [
            ("⚡ Infrastructure Expansion", f"Prioritize **{top_charger}** chargers - they average {top_charger_val:.0f} users/day. Focus on high-traffic corridors and city centers."),
            ("🎯 Targeted Deployment", f"City-center stations (within 10km) show {df_filtered[df_filtered['Distance_to_City_km'] < 10]['Avg_Users_Per_Day'].mean():.0f} avg users vs {df_filtered[df_filtered['Distance_to_City_km'] >= 10]['Avg_Users_Per_Day'].mean():.0f} for outer areas. Prioritize urban locations."),
            ("🌱 Green Energy Push", f"Only {(df_filtered['Renewable_Energy'] != 'None').sum()/len(df_filtered)*100:.1f}% of stations use renewable energy. Incentivize solar/wind adoption for sustainability goals."),
            ("🔧 Maintenance Optimization", f"High-maintenance stations (>10/year) correlate with {df_filtered[df_filtered['Maintenance_Per_Year'] > 10]['Rating'].mean():.1f}★ ratings. Investigate root causes."),
            ("💰 Pricing Strategy", f"Average cost is ${df_filtered['Cost_USD_per_kWh'].mean():.3f}/kWh. Consider dynamic pricing during peak hours (avg {df_filtered['Peak_Usage_Percent'].mean():.0f}% of daily usage)."),
            ("🏆 Operator Benchmarking", f"{top_operator} leads with {top_operator_rating:.2f}★ rating. Study their operational practices for industry best practices.")
        ]
        
        cols = st.columns(2)
        for i, (title, desc) in enumerate(recs):
            with cols[i % 2]:
                st.markdown(f"""
                <div class="charging-box">
                    <h4>{title}</h4>
                    <p>{desc}</p>
                </div>
                """, unsafe_allow_html=True)
        
        # Investment Priority Matrix
        st.markdown("#### 📊 Investment Priority Matrix")
        
        # Create priority matrix
        df_filtered['Usage_Score'] = (df_filtered['Avg_Users_Per_Day'] - df_filtered['Avg_Users_Per_Day'].min()) / \
                                     (df_filtered['Avg_Users_Per_Day'].max() - df_filtered['Avg_Users_Per_Day'].min())
        df_filtered['Rating_Score'] = df_filtered['Rating'] / 5
        df_filtered['Priority_Score'] = (df_filtered['Usage_Score'] * 0.4 + df_filtered['Rating_Score'] * 0.3 + 
                                         (100 - df_filtered['Availability_Percent']) / 100 * 0.3)
        
        fig, ax = plt.subplots(figsize=(14, 8))
        scatter = ax.scatter(df_filtered['Avg_Users_Per_Day'], df_filtered['Rating'], 
                            c=df_filtered['Priority_Score'], cmap='RdYlGn', s=80, alpha=0.7,
                            edgecolors='white', linewidth=0.5)
        ax.set_xlabel('Avg Users Per Day', fontsize=12)
        ax.set_ylabel('Station Rating', fontsize=12)
        ax.set_title('Investment Priority Matrix (Color = Priority Score)', fontsize=14, fontweight='bold')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Priority Score', fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        
        # Top priority stations
        st.markdown("##### 🎯 Top 10 Priority Stations for Investment")
        priority_stations = df_filtered.nlargest(10, 'Priority_Score')[['Station_ID', 'Charger_Type', 
                                                                         'Station_Operator', 'Avg_Users_Per_Day', 
                                                                         'Rating', 'Availability_Percent', 'Priority_Score']]
        st.dataframe(priority_stations.style.background_gradient(cmap='Greens', subset=['Priority_Score']),
                    use_container_width=True)
        
        # Final summary
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #00c6ff 0%, #0072ff 50%, #7c3aed 100%); 
                    border-radius: 20px; color: white; box-shadow: 0 10px 40px rgba(0, 198, 255, 0.4);">
            <h2 style="font-family: 'Orbitron', sans-serif;">⚡ Analysis Complete!</h2>
            <p style="font-size: 1.2rem;">Your EV charging network has been comprehensively analyzed.</p>
            <p>Leverage these insights to optimize infrastructure, improve customer experience, and drive sustainable growth!</p>
        </div>
        """, unsafe_allow_html=True)

else:
    # No data loaded - show welcome screen
    st.markdown("""
    <div class="main-header">
        <h1>⚡ SmartCharging Analytics</h1>
        <p>Uncovering EV Charging Behavior Patterns with AI-Powered Insights</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.warning("⚠️ Unable to generate data. Please check the application configuration.")
    
    st.markdown("""
    ### 📋 Expected Dataset Features
    
    The application analyzes EV charging station data with the following features:
    - **Station_ID** - Unique station identifier
    - **Latitude/Longitude** - Geographic coordinates  
    - **Charger_Type** - AC Level 1, AC Level 2, or DC Fast
    - **Charging_Capacity_kW** - Maximum charging power
    - **Cost_USD_per_kWh** - Cost per kilowatt-hour
    - **Availability_Percent** - Station uptime percentage
    - **Distance_to_City_km** - Distance to nearest city center
    - **Avg_Users_Per_Day** - Average daily usage
    - **Station_Operator** - Operating company
    - **Connector_Type** - Charging connector standard
    - **Installation_Year** - Year of installation
    - **Renewable_Energy** - Energy source type
    - **Rating** - User rating (1-5)
    - **Parking_Spots** - Number of parking spaces
    - **Maintenance_Per_Year** - Maintenance frequency
    """)