import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from prophet.serialize import model_from_json
import xgboost as xgb
from datetime import datetime
import streamlit as st
import pandas as pd
import requests
import math
import base64
from streamlit_option_menu import option_menu
import geocoder
import os
import folium
from streamlit_folium import st_folium

def calculate_haversine(lat1, lon1, lat2, lon2):
    """Calculates the straight-line distance in meters between two GPS coordinates."""
    R = 6371000  # Radius of Earth in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    
    return R * c

@st.cache_data(ttl=3600)
def fetch_weather_data(lat, lon):
    """Fetches 30 days of historical weather and 7 days of forecasted weather."""
    url = (f"https://api.open-meteo.com/v1/forecast?"
           f"latitude={lat}&longitude={lon}&"
           f"daily=temperature_2m_max,precipitation_sum&"
           f"past_days=30&forecast_days=7&timezone=auto")
    
    response = requests.get(url).json()
    
    weather_df = pd.DataFrame({
        'date': response['daily']['time'],
        'max_temp': response['daily']['temperature_2m_max'],
        'precipitation_mm': response['daily']['precipitation_sum']
    })
    
    weather_df['precipitation_mm'] = weather_df['precipitation_mm'].fillna(0)
    return weather_df

@st.cache_data(ttl=86400)
def fetch_spatial_data(lat, lon):
    """Queries OSM for POI counts and calculates distances to the nearest amenities."""
    overpass_url = "https://overpass-api.de/api/interpreter"
    headers = {'User-Agent': 'OptiChain-University-MVP/1.0'}
    
    overpass_query = f"""
    [out:json];
    (
      nwr["amenity"="school"](around:2000,{lat},{lon});
      nwr["tourism"](around:2000,{lat},{lon});
      nwr["building"="commercial"](around:2000,{lat},{lon});
      nwr["landuse"="residential"](around:2000,{lat},{lon});
      nwr["public_transport"](around:2000,{lat},{lon});
      nwr["highway"="bus_stop"](around:2000,{lat},{lon});
    );
    out center;
    """
    
    spatial_data = {
        'school_count_500m': 0, 'tourism_count_500m': 0, 'commercial_count_500m': 0,
        'dist_to_school_m': 500.0, 'dist_to_comm_m': 500.0, 
        'dist_to_res_m': 500.0, 'dist_to_transit_m': 500.0
    }
    
    try:
        response = requests.get(overpass_url, params={'data': overpass_query}, headers=headers)
        if response.status_code != 200:
            return spatial_data
            
        data = response.json()
        
        for element in data.get('elements', []):
            tags = element.get('tags', {})
            
            # Get coordinates (Ways/Relations return 'center', Nodes return 'lat'/'lon')
            poi_lat = element.get('lat') or element.get('center', {}).get('lat')
            poi_lon = element.get('lon') or element.get('center', {}).get('lon')
            
            if not poi_lat or not poi_lon:
                continue
                
            # Calculate distance from the store to this specific POI
            dist = calculate_haversine(lat, lon, poi_lat, poi_lon)
            
            # COUNTS (Only count if within 500m)
            if dist <= 500:
                if tags.get('amenity') == 'school': spatial_data['school_count_500m'] += 1
                elif 'tourism' in tags: spatial_data['tourism_count_500m'] += 1
                elif tags.get('building') == 'commercial': spatial_data['commercial_count_500m'] += 1

            # NEAREST DISTANCES (Update if this POI is closer than the previous closest)
            if tags.get('amenity') == 'school':
                spatial_data['dist_to_school_m'] = min(spatial_data['dist_to_school_m'], dist)
            elif tags.get('building') == 'commercial':
                spatial_data['dist_to_comm_m'] = min(spatial_data['dist_to_comm_m'], dist)
            elif tags.get('landuse') == 'residential':
                spatial_data['dist_to_res_m'] = min(spatial_data['dist_to_res_m'], dist)
            elif 'public_transport' in tags or tags.get('highway') == 'bus_stop':
                spatial_data['dist_to_transit_m'] = min(spatial_data['dist_to_transit_m'], dist)
                
        # Round distances
        for key in ['dist_to_school_m', 'dist_to_comm_m', 'dist_to_res_m', 'dist_to_transit_m']:
            spatial_data[key] = round(spatial_data[key], 1)
            
        return spatial_data

    except Exception as e:
        return spatial_data

@st.cache_data(ttl=86400) # Cache for 24 hours
def fetch_city_name(lat, lon):
    """Uses OpenStreetMap Nominatim to find the city name from coordinates."""
    url = f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lon}"

    headers = {'User-Agent': 'OptiChain'}
    
    try:
        response = requests.get(url, headers=headers).json()
        address = response.get('address', {})
        
        city = address.get('city') or address.get('town') or address.get('municipality') or "Unknown Location"
        return city
    except Exception:
        return "Location API Error"



class OptiChainPredictor:
    def __init__(self, mlr_model, prophet_model, xgb_model, shrinkage=0.25):
        self.mlr = mlr_model
        self.prophet = prophet_model
        self.xgb = xgb_model
        self.shrinkage = shrinkage

    def predict(self, input_df):
        spatial_features = ['dist_to_res_m', 'dist_to_transit_m', 'dist_to_comm_m', 
                            'dist_to_school_m', 'tourism_count_500m', 
                            'commercial_count_500m', 'school_count_500m', 'foot_traffic']
        weather_features = ['max_temp', 'precipitation_mm']
        
        mlr_pred = self.mlr.predict(input_df[spatial_features])
        
        prophet_df = input_df[['date']].rename(columns={'date': 'ds'})
        prophet_pred = self.prophet.predict(prophet_df)['yhat'].values
        
        xgb_pred = self.xgb.predict(input_df[weather_features])
    
        final_pred = (mlr_pred * 0.50) + (prophet_pred * 0.25) + (xgb_pred * 0.25)
        
        return np.clip(final_pred, a_min=0, a_max=None)

@st.cache_resource
def load_ensemble_pipeline(target_category):
    """Loads the models once and caches them in memory to prevent slow reloads."""
    
    # 1. Dynamically find the absolute path to the exported_models folder
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(current_dir, "exported_models")
    
    # 2. Build the exact paths for all three models
    mlr_path = os.path.join(model_dir, f'mlr_{target_category}.joblib')
    prophet_path = os.path.join(model_dir, f'prophet_{target_category}.json')
    xgb_path = os.path.join(model_dir, f'xgb_{target_category}.json')

    # 3. Load them using the bulletproof paths
    mlr_model = joblib.load(mlr_path)
    
    with open(prophet_path, 'r') as fin:
        prophet_model = model_from_json(json.load(fin))
        
    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(xgb_path)
    
    return OptiChainPredictor(mlr_model, prophet_model, xgb_model, shrinkage=0.25)

def generate_forecast_data(df, selected_option):
    """Runs the machine learning models and returns the computed dataframe and timeline anchors."""
    categories = ['tobacco', 'cold_beverages', 'hot_beverages', 
                  'foodservice', 'snacks', 'alcohol', 'essentials']
    display_options = ['Total Store Sales'] + [c.replace('_', ' ').title() for c in categories]
    
    plot_df = df.copy()
    plot_df['date'] = pd.to_datetime(plot_df['date'])
    
    with st.spinner(f"Running OptiChain Ensemble for {selected_option}..."):
        try:
            if selected_option == 'Total Store Sales':
                plot_df['Predicted Sales'] = 0.0
                plot_df['Actual Sales'] = 0.0
                
                for cat in categories:
                    model = load_ensemble_pipeline(cat)
                    plot_df['Predicted Sales'] += model.predict(plot_df)
                    plot_df['Actual Sales'] += plot_df[cat].fillna(0) 
                    
                last_actual_date = pd.to_datetime(df.dropna(subset=categories, how='all')['date'].max())
                plot_df.loc[plot_df['date'] > last_actual_date, 'Actual Sales'] = np.nan
                
            else:
                raw_category = categories[display_options.index(selected_option) - 1]
                model = load_ensemble_pipeline(raw_category)
                
                plot_df['Predicted Sales'] = model.predict(plot_df)
                plot_df['Actual Sales'] = plot_df[raw_category]
                
                last_actual_date = plot_df.dropna(subset=['Actual Sales'])['date'].max()

            if pd.isna(last_actual_date):
                last_actual_date = plot_df['date'].min() 
                
            start_date = last_actual_date - pd.Timedelta(days=14)
            end_date = last_actual_date + pd.Timedelta(days=14)
            
            # Return the computed data and the timeline bounds
            return plot_df, last_actual_date, start_date, end_date

        except Exception as e:
            st.error(f"Error generating forecast. Ensure all 21 model files are inside 'exported_models/'. Details: {e}")
            return None, None, None, None

def render_forecast_chart(plot_df, selected_option, start_date, end_date):
    """Renders only the 28-day line chart."""
    if plot_df is not None:
        mask = (plot_df['date'] > start_date) & (plot_df['date'] <= end_date)
        chart_df = plot_df.loc[mask, ['date', 'Actual Sales', 'Predicted Sales']].set_index('date')
        
        st.subheader(f"28-Day Demand Curve: {selected_option}")
        st.line_chart(chart_df, color=["#FF4B4B", "#0068C9"])

def render_forecast_metrics(plot_df, last_actual_date, start_date, end_date):
    """Renders the 14-day snapshot metric cards stacked vertically (in rows)."""
    if plot_df is not None:
        future_mask = (plot_df['date'] > last_actual_date) & (plot_df['date'] <= end_date)
        past_mask = (plot_df['date'] > start_date) & (plot_df['date'] <= last_actual_date)
        
        predicted_total = int(plot_df.loc[future_mask, 'Predicted Sales'].sum())
        past_total = int(plot_df.loc[past_mask, 'Actual Sales'].sum())
        trend = predicted_total - past_total
        
        st.markdown("### 14-Day Outlook Snapshot")
    
        st.metric("Predicted 14-Day Demand", f"{predicted_total} units", delta=f"{trend} vs last 14 days")
        
        st.metric("Previous 14-Day Sales", f"{past_total} units")
        
        peak_day = plot_df.loc[future_mask].loc[plot_df.loc[future_mask, 'Predicted Sales'].idxmax()]['date']
        st.metric("Peak Forecast Day", peak_day.strftime('%A, %b %d'))


def render_category_sales_bar_chart(df):
    """Renders a bar chart showing total actual sales per category over the past 30 days."""
    if df is not None:
        categories = ['tobacco', 'cold_beverages', 'hot_beverages', 
                      'foodservice', 'snacks', 'alcohol', 'essentials']
        
        plot_df = df.copy()
        plot_df['date'] = pd.to_datetime(plot_df['date'])
        
        # Find the "current" day (last day with actual sales data)
        last_actual_date = plot_df.dropna(subset=categories, how='all')['date'].max()
        
        # Filter for the past 30 days
        start_date = last_actual_date - pd.Timedelta(days=30)
        past_month_df = plot_df[(plot_df['date'] > start_date) & (plot_df['date'] <= last_actual_date)]
        
        # Sum the sales for each category
        category_totals = past_month_df[categories].sum()
        
        # Clean up the category names for the chart labels (e.g., "cold_beverages" -> "Cold Beverages")
        category_totals.index = [c.replace('_', ' ').title() for c in category_totals.index]
        
        # Render the UI
        st.subheader("Historical Sales by Category (Past 30 Days)")
        
        # Using Streamlit's native bar chart. We pass the blue color to match your theme.
        st.bar_chart(category_totals, color="#0068C9")

def calculate_stockout_risk(current_stock, predicted_sales_series):
    """
    Calculates exact days until stockout. If stock exceeds the prediction window,
    it extrapolates using the average daily demand.
    """
    if pd.isna(current_stock) or current_stock <= 0:
        return float('inf') # Using infinity so 'Unknowns' sort to the very bottom
        
    remaining_stock = current_stock
    days_left = 0
    
    # Burn through the actual model predictions day-by-day
    for daily_demand in predicted_sales_series:
        remaining_stock -= daily_demand
        if remaining_stock <= 0:
            return days_left
        days_left += 1
        
    # If we still have stock after the prediction window, extrapolate!
    avg_daily_demand = predicted_sales_series.mean()
    
    if avg_daily_demand > 0:
        extra_days = remaining_stock / avg_daily_demand
        return int(days_left + extra_days)
    else:
        return float('inf') # Demand is 0, stock will theoretically last forever

@st.cache_data(show_spinner=False)
def get_most_critical_item(df):
    """Scans all categories to find the one closest to stocking out."""
    categories = ['tobacco', 'cold_beverages', 'hot_beverages', 
                  'foodservice', 'snacks', 'alcohol', 'essentials']
    
    min_days = float('inf')
    critical_cat = None
    current_stock = 0
    
    for cat in categories:
        formatted_cat = cat.replace('_', ' ').title()
        
        # Run the math engine 
        plot_df, last_date, start_date, end_date = generate_forecast_data(df, formatted_cat)
        
        if plot_df is not None:
            future_mask = (plot_df['date'] > last_date) & (plot_df['date'] <= end_date)
            future_preds = plot_df.loc[future_mask, 'Predicted Sales']
            
            stock_col = f'stock_{cat}'
            if stock_col in df.columns:
                valid_stock = df[stock_col].dropna()
                if not valid_stock.empty:
                    today_stock = valid_stock.iloc[-1]
                    
                    days_left = calculate_stockout_risk(today_stock, future_preds)
                    
                    # Update the record if this one runs out faster than the previous worst
                    if days_left < min_days:
                        min_days = days_left
                        critical_cat = formatted_cat
                        current_stock = today_stock
                        
    return critical_cat, min_days, current_stock


# STREAMLIT USER INTERFACE & NAVIGATION


import base64
import streamlit as st

import base64
import streamlit as st

def set_background(image_file):


    current_dir = os.path.dirname(os.path.abspath(__file__))

    image_path = os.path.join(current_dir, image_file)
    
    with open(image_path, "rb") as f:
        encoded_string = base64.b64encode(f.read()).decode()
    
    css = f"""
    <style>
            #MainMenu {{visibility: hidden;}}
            footer {{visibility: hidden;}}
            header {{visibility: hidden;}}

    /* Main background image */
    .stApp {{
        background-image: url(data:image/png;base64,{encoded_string});
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}

    /* Completely remove the header */
    [data-testid="stHeader"] {{
        display: none !important;
    }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background-color: rgba(0, 0, 0, 0.1) !important;
        backdrop-filter: blur(10px);
        border-radius: 15px;
        margin: 15px !important;
        height: calc(100vh - 30px) !important;
        border: 1px solid rgba(255, 255, 255, 1); /* Solid white border */
        min-width: 240px !important;
        max-width: 240px !important;
    }}
    
    [data-testid="stSidebar"] > div:first-child {{
        background-color: transparent !important;
    }}
    
    /* Shift main content down */
    .block-container {{
        padding-top: 1rem !important; 
    }}

    /* Content Cells*/
    
    /* Target ANY container whose key includes "glass-card" */
    div[class*="st-key-glass-card"] {{
        background-color: rgba(0, 0, 0, 0.1) !important;
        backdrop-filter: blur(10px) !important;
        -webkit-backdrop-filter: blur(10px) !important; /* For Safari support */
        border-radius: 15px !important;
        border: 1px solid rgba(255, 255, 255, 1) !important;
        padding: 1.5rem !important;
    }}

    /* Force the inner container block to be transparent */
    div[class*="st-key-glass-card"] [data-testid="stVerticalBlock"] {{
        background-color: transparent !important;
    }}

    /* SHRINK METRIC TEXT */
    /* Targets the big number */
    [data-testid="stMetricValue"] {{
        font-size: 1.5rem !important; /* Adjust this number to go smaller/larger */
    }}
    
    /* Targets the label above the number */
    [data-testid="stMetricLabel"] {{
        font-size: 0.9rem !important;
    }}
    
    /* Targets the green/red delta indicator below the number */
    [data-testid="stMetricDelta"] {{
        font-size: 0.8rem !important;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

st.set_page_config(page_title="OptiChain Manager Dashboard", layout="wide")
set_background("optichain_background.png")
# --- Initialize Session State (Memory) ---
# This ensures data isn't lost when switching between tabs
if 'store_data' not in st.session_state:
    st.session_state.store_data = None

def get_default_location():
    """Fetches device location via IP, falls back to dataset defaults if blocked."""
    try:
        g = geocoder.ip('me')
        if g.latlng:
            return g.latlng[0], g.latlng[1]
    except Exception:
        pass
    return 14.178377, 121.183313

# Initialize coordinates dynamically on first load
if 'latitude' not in st.session_state or 'longitude' not in st.session_state:
    default_lat, default_lon = get_default_location()
    st.session_state.latitude = default_lat
    st.session_state.longitude = default_lon

# Sidebar Navigation
with st.sidebar:
    col1, col2, col3 = st.columns([0.2, 2, 0.2])
    with col2:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        logo_path = os.path.join(current_dir, "optichain_logo.png")
        
        st.image(logo_path, use_container_width=True)
    st.divider()
    
# The Option Menu
    page = option_menu(
        menu_title=None,  
        options=["Dashboard", "Store Analytics", "Data Management", "Inventory Health"],
        icons=['columns-gap', 'shop', 'database', 'clipboard-data'], 
        default_index=0,
    
        styles={
            "container": {
                "padding": "0 !important", 
                "background-color": "#6b82a3",
            },
            "icon": {
                "color": "white", 
                "font-size": "24px", 
                "display": "block", 
                "margin": "0 auto", 
                "margin-bottom": "5px"
            },
            "nav-link": {
                "font-size": "14px", 
                "text-align": "center", 
                "margin": "10px 0px", 
                "padding": "10px",
                "color": "white",
                "--hover-color": "rgba(255, 255, 255, 0.1)"
            },
            "nav-link-selected": {
                "background-color": "rgba(255, 255, 255, 0.2)",
                "border": "1px solid rgba(255, 255, 255, 0.8)",
                "box-shadow": "0 0 15px rgba(255, 255, 255, 0.2)",
                "font-weight": "bold"
            }
        }
    )
    



# PAGE ROUTING LOGIC

# DATA MANAGEMENBT
if page == "Data Management":
    st.subheader("Branch Setup & Data Sync")
    
    col1, col2 = st.columns(2)
    
    with col1:
        with st.container(border=True, key="glass-card-geospatial"):
            st.subheader("Geospatial Parameters")
            
            # Initialize Folium map centered on current session coordinates
            m = folium.Map(location=[st.session_state.latitude, st.session_state.longitude], zoom_start=14)
            
            # Add a red pin for the currently selected location
            folium.Marker(
                [st.session_state.latitude, st.session_state.longitude],
                tooltip="Current Store Location",
                icon=folium.Icon(color="red", icon="map-marker", prefix="fa")
            ).add_to(m)
            
            # Render the map in Streamlit and capture user interactions
            map_data = st_folium(m, height=350, use_container_width=True)
            
            # Check if the user clicked the map to drop a new pin
            if map_data and map_data.get("last_clicked"):
                clicked_lat = map_data["last_clicked"]["lat"]
                clicked_lon = map_data["last_clicked"]["lng"]
                
                # Update session state and refresh the app to move the pin visually
                if clicked_lat != st.session_state.latitude or clicked_lon != st.session_state.longitude:
                    st.session_state.latitude = clicked_lat
                    st.session_state.longitude = clicked_lon
                    st.rerun()

            # Display the current coordinates text below the map
            st.caption(f"Selected Coordinates: {st.session_state.latitude:.6f}, {st.session_state.longitude:.6f}")


            if st.button("Verify Location & Fetch Features"):
                with st.spinner("Pinging OpenStreetMap..."):
                    city_name = fetch_city_name(st.session_state.latitude, st.session_state.longitude)
                    spatial_dict = fetch_spatial_data(st.session_state.latitude, st.session_state.longitude)
                    
                    st.success(f"**Location Confirmed:** {city_name}")
                    
                    # Display the fetched features nicely
                    st.markdown("### Surrounding Infrastructure")
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    metric_col1.metric("Schools", spatial_dict['school_count_500m'])
                    metric_col2.metric("Tourism Spots", spatial_dict['tourism_count_500m'])
                    metric_col3.metric("Commercial Bldgs", spatial_dict['commercial_count_500m'])
                    metric_col1.metric("Nearest Transit", f"{spatial_dict['dist_to_transit_m']}m")
                    metric_col2.metric("Nearest School", f"{spatial_dict['dist_to_school_m']}m")
                    metric_col3.metric("Nearest Residential", f"{spatial_dict['dist_to_res_m']}m")

            if st.button("Sync to My Location"):
                with st.spinner("Finding your location..."):
                    lat, lon = get_default_location()
                    st.session_state.latitude = lat
                    st.session_state.longitude = lon
                    st.rerun()

            with col2:
                with st.container(border=True, key="glass-card-operational-sync"):
                    st.subheader("Operational Sync")
                    
                    def process_and_sync_data(file_path):
                        """Reads the local CSV, fetches API data, and saves to session state."""
                        with st.spinner("Reading local file and fetching live API data..."):
                            try:
                                base_df = pd.read_csv(file_path)
                                weather_df = fetch_weather_data(st.session_state.latitude, st.session_state.longitude)
                                spatial_dict = fetch_spatial_data(st.session_state.latitude, st.session_state.longitude)
                                
                                merged_df = pd.merge(base_df, weather_df, on='date', how='left')
                                
                                merged_df['school_count_500m'] = spatial_dict['school_count_500m']
                                merged_df['tourism_count_500m'] = spatial_dict['tourism_count_500m']
                                merged_df['commercial_count_500m'] = spatial_dict['commercial_count_500m']
                                merged_df['dist_to_res_m'] = spatial_dict['dist_to_res_m']
                                merged_df['dist_to_transit_m'] = spatial_dict['dist_to_transit_m']
                                merged_df['dist_to_comm_m'] = spatial_dict['dist_to_comm_m']
                                merged_df['dist_to_school_m'] = spatial_dict['dist_to_school_m']
                                
                                st.session_state.store_data = merged_df
                                st.success("Operational Data synced and ready for forecasting!")
                                
                            except Exception as e:
                                st.error(f"Data Sync Failed: {e}")

                # Helper functions to remember the last used file
                CONFIG_FILE = "app_config.json"
                
                def get_target_file():
                    if os.path.exists(CONFIG_FILE):
                        with open(CONFIG_FILE, "r") as f:
                            return json.load(f).get("target_file", "manager_upload_clean.csv")
                    return "manager_upload_clean.csv" # Default fallback

                def set_target_file(filename):
                    with open(CONFIG_FILE, "w") as f:
                        json.dump({"target_file": filename}, f)

                # Get the currently active file from our config
                target_file = get_target_file()
                
                # Keep track of the last processed file to prevent infinite re-syncing
                if 'last_processed_file' not in st.session_state:
                    st.session_state.last_processed_file = None

                st.markdown("Link your local database to OptiChain. Upload a new CSV or sync the currently active file.")
                
                # File uploader
                uploaded_file = st.file_uploader("Upload new CSV database", type=["csv"])
                
                # If a file is uploaded AND it's a new file we haven't processed yet today
                if uploaded_file is not None and uploaded_file.name != st.session_state.last_processed_file:
                    
                    # Save it locally
                    with open(uploaded_file.name, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Update configs
                    set_target_file(uploaded_file.name)
                    target_file = uploaded_file.name
                    st.session_state.last_processed_file = uploaded_file.name # Mark as processed
                    
                    # INSTANTLY trigger the sync
                    process_and_sync_data(target_file)

                st.info(f"**Targeting Local File:** `{target_file}`")
                
                # Provide a manual button just in case they open the app without uploading a new file
                if not os.path.exists(target_file):
                    st.error(f"Cannot find '{target_file}'. Please upload your CSV file first.")
                else:
                    if st.button("Manual Sync / Refresh", type="primary"):
                        process_and_sync_data(target_file)
                
                # Helper functions to remember the last used file
                CONFIG_FILE = "app_config.json"
                
                def get_target_file():
                    if os.path.exists(CONFIG_FILE):
                        with open(CONFIG_FILE, "r") as f:
                            return json.load(f).get("target_file", "manager_upload_clean.csv")
                    return "manager_upload_clean.csv"

                def set_target_file(filename):
                    with open(CONFIG_FILE, "w") as f:
                        json.dump({"target_file": filename}, f)

                # Get the currently active file
                target_file = get_target_file()
                
                st.markdown("Link your local database to OptiChain. Upload a new CSV or sync the currently active file.")
                
                # File uploader to accept new files
                uploaded_file = st.file_uploader("Upload new CSV database", type=["csv"])
                
                if uploaded_file is not None:
                    # Save the uploaded file to the app's directory
                    with open(uploaded_file.name, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    set_target_file(uploaded_file.name)
                    target_file = uploaded_file.name
                    st.success(f"File '{target_file}' saved and set as active database!")

                st.info(f"**Targeting Local File:** `{target_file}`")
                
                # Verify the file actually exists on the computer before trying to read it
                if not os.path.exists(target_file):
                    st.error(f"Cannot find '{target_file}'. Please upload your CSV file first.")
                else:
                    if st.button("Sync Target File", type="primary"):
                        with st.spinner("Reading local file and fetching live API data..."):
                            try:

                                base_df = pd.read_csv(target_file)
                                
                                # Fetch Live APIs
                                weather_df = fetch_weather_data(st.session_state.latitude, st.session_state.longitude)
                                spatial_dict = fetch_spatial_data(st.session_state.latitude, st.session_state.longitude)
                                
                                # Merge Weather Data onto the CSV based on the 'date' column
                                merged_df = pd.merge(base_df, weather_df, on='date', how='left')
                                
                                # Inject Spatial Data 
                                merged_df['school_count_500m'] = spatial_dict['school_count_500m']
                                merged_df['tourism_count_500m'] = spatial_dict['tourism_count_500m']
                                merged_df['commercial_count_500m'] = spatial_dict['commercial_count_500m']
                                
                                merged_df['dist_to_res_m'] = spatial_dict['dist_to_res_m']
                                merged_df['dist_to_transit_m'] = spatial_dict['dist_to_transit_m']
                                merged_df['dist_to_comm_m'] = spatial_dict['dist_to_comm_m']
                                merged_df['dist_to_school_m'] = spatial_dict['dist_to_school_m']
                                
                                # Save to memory
                                st.session_state.store_data = merged_df
                                st.success("Operational Data synced and ready for forecasting!")
                                
                            except Exception as e:
                                st.error(f"Data Sync Failed: {e}")

elif page == "Store Analytics":
    st.subheader("Store Analytics")
    col1, col2 = st.columns(2)
    plot_df, last_date, start_date, end_date = generate_forecast_data(st.session_state.store_data, 'Total Store Sales')
    with col1:
        with st.container(border=True, key="glass-card-graph2"):
            render_category_sales_bar_chart(st.session_state.store_data)
    with col2:
        with st.container(border=True, key="glass-card"):
            categories = ['tobacco', 'cold_beverages', 'hot_beverages', 
                        'foodservice', 'snacks', 'alcohol', 'essentials']
            
            display_options = ['Total Store Sales'] + [c.replace('_', ' ').title() for c in categories]

            selected_option = st.selectbox("Select Product Category to Analyze", display_options)
            plot_df, last_date, start_date, end_date = generate_forecast_data(st.session_state.store_data, selected_option)
            render_forecast_chart(plot_df, selected_option, start_date, end_date)


# DASHBOARD
elif page == "Dashboard":
    st.subheader("Forecast Dashboard")
    
    if st.session_state.store_data is None:
        st.warning("No data found. Please go to **Data Management** and upload your store CSV first.")
    else:
        plot_df, last_date, start_date, end_date = generate_forecast_data(st.session_state.store_data, 'Total Store Sales')
        col1, col2 = st.columns([1.5, 5])
        with col1:  
            with st.container(border=True, key="glass-card-forecast"):
                render_forecast_metrics(plot_df, last_date, start_date, end_date)
            with st.container(border=True, key="glass-card-alert"):
                
                with st.spinner("Scanning inventory risks..."):
                    crit_cat, crit_days, crit_stock = get_most_critical_item(st.session_state.store_data)
                    
                    if crit_cat and crit_days != float('inf'):
                        if crit_days <= 3:
                            st.error(f"**{crit_cat}**\n\nRuns out in **{crit_days} days**.\n\n*(Stock: {crit_stock})*")
                        elif crit_days <= 7:
                            st.warning(f"**{crit_cat}**\n\nRuns out in **{crit_days} days**.\n\n*(Stock: {crit_stock})*")
                        else:
                            st.success(f"**All Categories Healthy**\n\nClosest risk is {crit_cat} ({crit_days} days).")
                    else:
                        st.info("No starting inventory found in CSV.")
        with col2:
            with st.container(border=True, key="glass-card-dashboardgraph"):
                render_forecast_chart(plot_df, 'Total Store Sales', start_date, end_date)
        #


# NVENTORY HEALTH

elif page == "Inventory Health":
    st.subheader("Inventory Health & Alerts")
    
    if st.session_state.store_data is None:
        st.warning("No data found. Please go to **Data Management** and sync your store CSV first.")
    else:
        with st.container(border=True, key="glass-card-inventory"):
            categories = ['tobacco', 'cold_beverages', 'hot_beverages', 
                        'foodservice', 'snacks', 'alcohol', 'essentials']
            
            inventory_status = []
            
            with st.spinner("Analyzing inventory burn rates across all categories..."):
                for cat in categories:
                    formatted_cat = cat.replace('_', ' ').title()
                    
                    plot_df, last_date, start_date, end_date = generate_forecast_data(st.session_state.store_data, formatted_cat)
                    
                    if plot_df is not None:
                        future_mask = (plot_df['date'] > last_date) & (plot_df['date'] <= end_date)
                        future_preds = plot_df.loc[future_mask, 'Predicted Sales']
                    
                        stock_col = f'stock_{cat}'
                        if stock_col in st.session_state.store_data.columns:
                            # Grab the most recently recorded stock level 
                            valid_stock = st.session_state.store_data[stock_col].dropna()
                            if not valid_stock.empty:
                                today_stock = valid_stock.iloc[-1]
                            else:
                                today_stock = np.nan
                        else:
                            today_stock = np.nan
                            
                        days_left = calculate_stockout_risk(today_stock, future_preds)
                        
                        inventory_status.append({
                            'category': formatted_cat,
                            'days_left': days_left,
                            'current_stock': today_stock
                        })

            # Sort the list
            inventory_status.sort(key=lambda x: x['days_left'])
            
            # Render the UI elements in sorted order
            for item in inventory_status:
                cat_name = item['category']
                days = item['days_left']
                stock = item['current_stock']
                
                if days == float('inf'):
                    st.info(f"**{cat_name}**: No starting inventory provided in the CSV.")
                elif days <= 3:
                    st.error(f"**CRITICAL - {cat_name}**: Expected to run out in **{days} days**! (Current Stock: {stock})")
                elif days <= 7:
                    st.warning(f"**LOW STOCK - {cat_name}**: Expected to run out in **{days} days**. (Current Stock: {stock})")
                else:
                    st.success(f"**HEALTHY - {cat_name}**: Safe for **{days} days**. (Current Stock: {stock})")
