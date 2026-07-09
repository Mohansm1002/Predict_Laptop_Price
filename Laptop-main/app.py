import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
LABEL_ENCODERS_PATH = BASE_DIR / "label_encoders.pkl"
FEATURE_COLUMNS_PATH = BASE_DIR / "feature_columns.pkl"
DATA_PATH = BASE_DIR / "laptop_data.csv"

# Page configuration
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        border: 2px solid #1f77b4;
        text-align: center;
        margin-top: 2rem;
    }
    .price-display {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_model():
    """Load the trained model and encoders"""
    try:
        with MODEL_PATH.open('rb') as f:
            model = pickle.load(f)
        with LABEL_ENCODERS_PATH.open('rb') as f:
            label_encoders = pickle.load(f)
        with FEATURE_COLUMNS_PATH.open('rb') as f:
            feature_columns = pickle.load(f)
        return model, label_encoders, feature_columns
    except FileNotFoundError:
        return None, None, None

def extract_ram_gb(ram_str):
    """Extract RAM in GB"""
    if pd.isna(ram_str):
        return 8
    match = re.search(r'(\d+)GB', str(ram_str))
    return int(match.group(1)) if match else 8

def extract_weight_kg(weight_str):
    """Extract weight in kg"""
    if pd.isna(weight_str):
        return 2.0
    match = re.search(r'([\d.]+)kg', str(weight_str))
    return float(match.group(1)) if match else 2.0

def extract_screen_resolution(resolution_str):
    """Extract screen resolution features"""
    if pd.isna(resolution_str):
        return 1920, 1080, False, False
    
    resolution_str = str(resolution_str)
    match = re.search(r'(\d+)x(\d+)', resolution_str)
    width = int(match.group(1)) if match else 1920
    height = int(match.group(2)) if match else 1080
    has_ips = 'IPS' in resolution_str
    has_touchscreen = 'Touchscreen' in resolution_str or 'Touch' in resolution_str
    
    return width, height, has_ips, has_touchscreen

def extract_cpu_features(cpu_str):
    """Extract CPU features"""
    if pd.isna(cpu_str):
        return 'Intel', 'i5', 2.0
    
    cpu_str = str(cpu_str).lower()
    brand = 'AMD' if 'amd' in cpu_str else 'Intel'
    
    if 'i7' in cpu_str:
        proc_type = 'i7'
    elif 'i5' in cpu_str:
        proc_type = 'i5'
    elif 'i3' in cpu_str:
        proc_type = 'i3'
    elif 'ryzen' in cpu_str:
        proc_type = 'Ryzen'
    elif 'celeron' in cpu_str:
        proc_type = 'Celeron'
    elif 'pentium' in cpu_str:
        proc_type = 'Pentium'
    elif 'atom' in cpu_str:
        proc_type = 'Atom'
    elif 'core m' in cpu_str:
        proc_type = 'Core M'
    else:
        proc_type = 'Other'
    
    match = re.search(r'([\d.]+)ghz', cpu_str)
    clock_speed = float(match.group(1)) if match else 2.0
    
    return brand, proc_type, clock_speed

def extract_memory_features(memory_str):
    """Extract memory/storage features"""
    if pd.isna(memory_str):
        return 256, 'SSD', False
    
    memory_str = str(memory_str)
    has_hybrid = '+' in memory_str
    
    ssd_match = re.search(r'(\d+)GB\s*SSD', memory_str, re.IGNORECASE)
    ssd_size = int(ssd_match.group(1)) if ssd_match else 0
    
    hdd_match = re.search(r'(\d+)TB\s*HDD', memory_str, re.IGNORECASE)
    hdd_size = int(hdd_match.group(1)) * 1000 if hdd_match else 0
    
    if ssd_size == 0:
        hdd_gb_match = re.search(r'(\d+)GB\s*HDD', memory_str, re.IGNORECASE)
        if hdd_gb_match:
            hdd_size = int(hdd_gb_match.group(1))
    
    flash_match = re.search(r'(\d+)GB\s*Flash', memory_str, re.IGNORECASE)
    flash_size = int(flash_match.group(1)) if flash_match else 0
    
    total_size = max(ssd_size, hdd_size, flash_size)
    
    if 'SSD' in memory_str:
        storage_type = 'SSD'
    elif 'HDD' in memory_str:
        storage_type = 'HDD'
    elif 'Flash' in memory_str:
        storage_type = 'Flash'
    else:
        storage_type = 'Other'
    
    return total_size, storage_type, has_hybrid

def extract_gpu_features(gpu_str):
    """Extract GPU features"""
    if pd.isna(gpu_str):
        return 'Intel', False
    
    gpu_str = str(gpu_str)
    if 'nvidia' in gpu_str.lower() or 'geforce' in gpu_str.lower():
        brand = 'Nvidia'
    elif 'amd' in gpu_str.lower() or 'radeon' in gpu_str.lower():
        brand = 'AMD'
    else:
        brand = 'Intel'
    
    is_dedicated = 'nvidia' in gpu_str.lower() or ('amd' in gpu_str.lower() and 'radeon' in gpu_str.lower())
    
    return brand, is_dedicated

def preprocess_input(user_input, label_encoders, feature_columns):
    """Preprocess user input for prediction"""
    # Extract features from user input
    ram_gb = extract_ram_gb(user_input.get('Ram', '8GB'))
    weight_kg = extract_weight_kg(user_input.get('Weight', '2.0kg'))
    
    screen_features = extract_screen_resolution(user_input.get('ScreenResolution', '1920x1080'))
    screen_width = screen_features[0]
    screen_height = screen_features[1]
    has_ips = screen_features[2]
    has_touchscreen = screen_features[3]
    
    cpu_features = extract_cpu_features(user_input.get('Cpu', 'Intel Core i5 2.0GHz'))
    cpu_brand = cpu_features[0]
    cpu_type = cpu_features[1]
    cpu_speed = cpu_features[2]
    
    memory_features = extract_memory_features(user_input.get('Memory', '256GB SSD'))
    storage_size = memory_features[0]
    storage_type = memory_features[1]
    has_hybrid = memory_features[2]
    
    gpu_features = extract_gpu_features(user_input.get('Gpu', 'Intel HD Graphics'))
    gpu_brand = gpu_features[0]
    gpu_dedicated = gpu_features[1]
    
    # Create feature dictionary
    features = {
        'Company': user_input.get('Company', 'Dell'),
        'TypeName': user_input.get('TypeName', 'Notebook'),
        'Inches': user_input.get('Inches', 15.6),
        'OpSys': user_input.get('OpSys', 'Windows 10'),
        'Ram_GB': ram_gb,
        'Weight_KG': weight_kg,
        'Screen_Width': screen_width,
        'Screen_Height': screen_height,
        'Has_IPS': int(has_ips),
        'Has_Touchscreen': int(has_touchscreen),
        'CPU_Brand': cpu_brand,
        'CPU_Type': cpu_type,
        'CPU_Speed': cpu_speed,
        'Storage_Size': storage_size,
        'Storage_Type': storage_type,
        'Has_Hybrid': int(has_hybrid),
        'GPU_Brand': gpu_brand,
        'GPU_Dedicated': int(gpu_dedicated)
    }
    
    # Create DataFrame
    X = pd.DataFrame([features])
    
    # Encode categorical variables
    categorical_cols = ['Company', 'TypeName', 'OpSys', 'CPU_Brand', 'CPU_Type', 
                       'Storage_Type', 'GPU_Brand']
    
    for col in categorical_cols:
        if col in label_encoders:
            try:
                # Handle unseen categories
                if X[col].iloc[0] not in label_encoders[col].classes_:
                    # Use the most common class as default
                    X[col].iloc[0] = label_encoders[col].classes_[0]
                X[col] = label_encoders[col].transform(X[col].astype(str))
            except:
                X[col] = 0
    
    # Reorder columns to match training data
    X = X[feature_columns]
    
    return X

def main():
    """Main Streamlit application"""
    st.markdown('<h1 class="main-header">💻 Laptop Price Predictor</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    model, label_encoders, feature_columns = load_model()
    
    if model is None:
        st.error("⚠️ Model files not found! Please run `python train_model.py` first to train the model.")
        st.info("The model files (model.pkl, label_encoders.pkl, feature_columns.pkl) need to be generated before using this app.")
        return
    
    # Sidebar for input
    st.sidebar.header("📝 Laptop Specifications")
    
    # Load unique values from dataset for dropdowns
    try:
        df_sample = pd.read_csv(DATA_PATH)
        companies = sorted(df_sample['Company'].unique().tolist())
        types = sorted(df_sample['TypeName'].unique().tolist())
        opsys = sorted(df_sample['OpSys'].unique().tolist())
    except:
        companies = ['Apple', 'Dell', 'HP', 'Lenovo', 'Asus', 'Acer', 'MSI', 'Microsoft', 'Chuwi']
        types = ['Ultrabook', 'Notebook', 'Gaming', '2 in 1 Convertible', 'Netbook', 'Workstation']
        opsys = ['Windows 10', 'Windows 7', 'macOS', 'Linux', 'No OS', 'Mac OS X', 'Windows 10 S', 'Android']
    
    # Input fields
    company = st.sidebar.selectbox("Company", companies, index=companies.index('Dell') if 'Dell' in companies else 0)
    type_name = st.sidebar.selectbox("Type", types, index=types.index('Notebook') if 'Notebook' in types else 0)
    inches = st.sidebar.slider("Screen Size (inches)", 10.0, 18.0, 15.6, 0.1)
    opsys_val = st.sidebar.selectbox("Operating System", opsys, index=opsys.index('Windows 10') if 'Windows 10' in opsys else 0)
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("💾 Memory & Storage")
    
    ram_options = ['4GB', '8GB', '12GB', '16GB', '32GB']
    ram = st.sidebar.selectbox("RAM", ram_options, index=1)
    
    storage_type = st.sidebar.selectbox("Storage Type", ['SSD', 'HDD', 'Flash Storage', 'Hybrid'])
    storage_size = st.sidebar.number_input("Storage Size (GB)", min_value=32, max_value=2048, value=256, step=32)
    
    if storage_type == 'Hybrid':
        storage_size2 = st.sidebar.number_input("Secondary Storage Size (GB)", min_value=500, max_value=2000, value=1000, step=100)
        memory_str = f"{storage_size}GB SSD + {storage_size2}GB HDD"
    else:
        memory_str = f"{storage_size}GB {storage_type}"
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🖥️ Display")
    
    resolution_options = [
        '1366x768',
        '1440x900',
        '1920x1080 (Full HD)',
        '2560x1600',
        '2880x1800',
        '3200x1800 (Quad HD+)',
        '2304x1440'
    ]
    resolution = st.sidebar.selectbox("Screen Resolution", resolution_options, index=2)
    
    # Extract resolution numbers
    res_match = re.search(r'(\d+)x(\d+)', resolution)
    if res_match:
        screen_res = f"{res_match.group(1)}x{res_match.group(2)}"
    else:
        screen_res = "1920x1080"
    
    has_ips = st.sidebar.checkbox("IPS Panel", value=False)
    has_touchscreen = st.sidebar.checkbox("Touchscreen", value=False)
    
    if has_ips:
        screen_res = f"IPS Panel {screen_res}"
    if has_touchscreen:
        screen_res = f"{screen_res} / Touchscreen"
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Processor")
    
    cpu_brand = st.sidebar.selectbox("CPU Brand", ['Intel', 'AMD'], index=0)
    cpu_type = st.sidebar.selectbox("CPU Type", ['i3', 'i5', 'i7', 'i9', 'Ryzen 3', 'Ryzen 5', 'Ryzen 7', 'Celeron', 'Pentium', 'Atom', 'Core M'], index=1)
    cpu_speed = st.sidebar.slider("CPU Speed (GHz)", 1.0, 4.0, 2.5, 0.1)
    cpu_str = f"{cpu_brand} Core {cpu_type} {cpu_speed}GHz" if cpu_brand == 'Intel' else f"{cpu_brand} {cpu_type} {cpu_speed}GHz"
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎮 Graphics")
    
    gpu_brand = st.sidebar.selectbox("GPU Brand", ['Intel', 'Nvidia', 'AMD'], index=0)
    gpu_dedicated = st.sidebar.checkbox("Dedicated GPU", value=False)
    
    if gpu_dedicated:
        if gpu_brand == 'Nvidia':
            gpu_str = "Nvidia GeForce GTX 1050"
        elif gpu_brand == 'AMD':
            gpu_str = "AMD Radeon RX 560"
        else:
            gpu_str = "Intel HD Graphics"
    else:
        gpu_str = "Intel HD Graphics 620"
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚖️ Physical")
    
    weight = st.sidebar.slider("Weight (kg)", 0.5, 5.0, 2.0, 0.1)
    weight_str = f"{weight}kg"
    
    # Prepare input dictionary
    user_input = {
        'Company': company,
        'TypeName': type_name,
        'Inches': inches,
        'ScreenResolution': screen_res,
        'Cpu': cpu_str,
        'Ram': ram,
        'Memory': memory_str,
        'Gpu': gpu_str,
        'OpSys': opsys_val,
        'Weight': weight_str
    }
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Selected Specifications")
        
        spec_data = {
            'Specification': ['Company', 'Type', 'Screen Size', 'Resolution', 'RAM', 
                            'Storage', 'CPU', 'GPU', 'OS', 'Weight'],
            'Value': [company, type_name, f"{inches}\"", screen_res, ram, 
                     memory_str, cpu_str, gpu_str, opsys_val, weight_str]
        }
        spec_df = pd.DataFrame(spec_data)
        st.dataframe(spec_df, use_container_width=True, hide_index=True)
    
    with col2:
        st.subheader("💰 Price Prediction")
        
        if st.button("🔮 Predict Price", type="primary", use_container_width=True):
            # Preprocess input
            X = preprocess_input(user_input, label_encoders, feature_columns)
            
            # Make prediction
            prediction = model.predict(X)[0]
            
            # Display prediction
            st.markdown(f'<div class="prediction-box">', unsafe_allow_html=True)
            st.markdown(f'<div class="price-display">₹{prediction:,.2f}</div>', unsafe_allow_html=True)
            st.markdown(f'</div>', unsafe_allow_html=True)
            
            # Additional info
            st.info(f"💡 Estimated price: **₹{prediction:,.0f}**")
    
    # Footer
    st.markdown("---")
    st.markdown("### 📈 Model Information")
    st.info("This model uses Random Forest Regression trained on laptop specifications to predict prices. "
            "The predictions are estimates based on historical data and may vary from actual market prices.")
    
    # Data preview section
    with st.expander("📋 View Sample Data"):
        try:
            df_preview = pd.read_csv(DATA_PATH)
            st.dataframe(df_preview.head(10), use_container_width=True)
        except:
            st.write("Unable to load dataset preview.")

if __name__ == "__main__":
    main()
