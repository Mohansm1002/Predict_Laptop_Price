import pandas as pd
import numpy as np
import re
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "laptop_data.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
LABEL_ENCODERS_PATH = BASE_DIR / "label_encoders.pkl"
FEATURE_COLUMNS_PATH = BASE_DIR / "feature_columns.pkl"

def extract_ram_gb(ram_str):
    """Extract RAM in GB from string like '8GB'"""
    if pd.isna(ram_str):
        return 8  # default
    match = re.search(r'(\d+)GB', str(ram_str))
    return int(match.group(1)) if match else 8

def extract_weight_kg(weight_str):
    """Extract weight in kg from string like '1.37kg'"""
    if pd.isna(weight_str):
        return 2.0  # default
    match = re.search(r'([\d.]+)kg', str(weight_str))
    return float(match.group(1)) if match else 2.0

def extract_screen_resolution(resolution_str):
    """Extract screen resolution features"""
    if pd.isna(resolution_str):
        return 1920, 1080, False, False
    
    resolution_str = str(resolution_str)
    
    # Extract resolution
    match = re.search(r'(\d+)x(\d+)', resolution_str)
    width = int(match.group(1)) if match else 1920
    height = int(match.group(2)) if match else 1080
    
    # Check for IPS panel
    has_ips = 'IPS' in resolution_str
    
    # Check for touchscreen
    has_touchscreen = 'Touchscreen' in resolution_str or 'Touch' in resolution_str
    
    return width, height, has_ips, has_touchscreen

def extract_cpu_features(cpu_str):
    """Extract CPU features"""
    if pd.isna(cpu_str):
        return 'Intel', 'i5', 2.0
    
    cpu_str = str(cpu_str).lower()
    
    # Brand
    brand = 'AMD' if 'amd' in cpu_str else 'Intel'
    
    # Processor type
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
    
    # Clock speed
    match = re.search(r'([\d.]+)ghz', cpu_str)
    clock_speed = float(match.group(1)) if match else 2.0
    
    return brand, proc_type, clock_speed

def extract_memory_features(memory_str):
    """Extract memory/storage features"""
    if pd.isna(memory_str):
        return 256, 'SSD', False
    
    memory_str = str(memory_str)
    
    # Check for hybrid storage
    has_hybrid = '+' in memory_str
    
    # Extract SSD size
    ssd_match = re.search(r'(\d+)GB\s*SSD', memory_str, re.IGNORECASE)
    ssd_size = int(ssd_match.group(1)) if ssd_match else 0
    
    # Extract HDD size
    hdd_match = re.search(r'(\d+)TB\s*HDD', memory_str, re.IGNORECASE)
    hdd_size = int(hdd_match.group(1)) * 1000 if hdd_match else 0
    
    # If no SSD, check for HDD in GB
    if ssd_size == 0:
        hdd_gb_match = re.search(r'(\d+)GB\s*HDD', memory_str, re.IGNORECASE)
        if hdd_gb_match:
            hdd_size = int(hdd_gb_match.group(1))
    
    # Flash storage
    flash_match = re.search(r'(\d+)GB\s*Flash', memory_str, re.IGNORECASE)
    flash_size = int(flash_match.group(1)) if flash_match else 0
    
    total_size = max(ssd_size, hdd_size, flash_size)
    
    # Storage type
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
    
    # Brand
    if 'nvidia' in gpu_str.lower() or 'geforce' in gpu_str.lower():
        brand = 'Nvidia'
    elif 'amd' in gpu_str.lower() or 'radeon' in gpu_str.lower():
        brand = 'AMD'
    else:
        brand = 'Intel'
    
    # Check if dedicated
    is_dedicated = 'nvidia' in gpu_str.lower() or ('amd' in gpu_str.lower() and 'radeon' in gpu_str.lower())
    
    return brand, is_dedicated

def preprocess_data(df):
    """Preprocess the dataset"""
    print("Preprocessing data...")
    
    # Create a copy
    data = df.copy()
    
    # Extract features
    data['Ram_GB'] = data['Ram'].apply(extract_ram_gb)
    data['Weight_KG'] = data['Weight'].apply(extract_weight_kg)
    
    # Screen resolution features
    screen_features = data['ScreenResolution'].apply(extract_screen_resolution)
    data['Screen_Width'] = screen_features.apply(lambda x: x[0])
    data['Screen_Height'] = screen_features.apply(lambda x: x[1])
    data['Has_IPS'] = screen_features.apply(lambda x: x[2])
    data['Has_Touchscreen'] = screen_features.apply(lambda x: x[3])
    
    # CPU features
    cpu_features = data['Cpu'].apply(extract_cpu_features)
    data['CPU_Brand'] = cpu_features.apply(lambda x: x[0])
    data['CPU_Type'] = cpu_features.apply(lambda x: x[1])
    data['CPU_Speed'] = cpu_features.apply(lambda x: x[2])
    
    # Memory features
    memory_features = data['Memory'].apply(extract_memory_features)
    data['Storage_Size'] = memory_features.apply(lambda x: x[0])
    data['Storage_Type'] = memory_features.apply(lambda x: x[1])
    data['Has_Hybrid'] = memory_features.apply(lambda x: x[2])
    
    # GPU features
    gpu_features = data['Gpu'].apply(extract_gpu_features)
    data['GPU_Brand'] = gpu_features.apply(lambda x: x[0])
    data['GPU_Dedicated'] = gpu_features.apply(lambda x: x[1])
    
    # Select features for modeling
    feature_columns = [
        'Company', 'TypeName', 'Inches', 'OpSys',
        'Ram_GB', 'Weight_KG',
        'Screen_Width', 'Screen_Height', 'Has_IPS', 'Has_Touchscreen',
        'CPU_Brand', 'CPU_Type', 'CPU_Speed',
        'Storage_Size', 'Storage_Type', 'Has_Hybrid',
        'GPU_Brand', 'GPU_Dedicated'
    ]
    
    X = data[feature_columns].copy()
    y = data['Price'].copy()
    
    # Encode categorical variables
    label_encoders = {}
    categorical_cols = ['Company', 'TypeName', 'OpSys', 'CPU_Brand', 'CPU_Type', 
                       'Storage_Type', 'GPU_Brand']
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    # Convert boolean to int
    X['Has_IPS'] = X['Has_IPS'].astype(int)
    X['Has_Touchscreen'] = X['Has_Touchscreen'].astype(int)
    X['Has_Hybrid'] = X['Has_Hybrid'].astype(int)
    X['GPU_Dedicated'] = X['GPU_Dedicated'].astype(int)
    
    return X, y, label_encoders, feature_columns

def train_model():
    """Train the machine learning model"""
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Preprocess data
    X, y, label_encoders, feature_columns = preprocess_data(df)
    
    # Split data
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    print("\nTraining Random Forest model...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate model
    print("\nEvaluating model...")
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print(f"\nTraining Metrics:")
    print(f"  MAE: {train_mae:.2f}")
    print(f"  RMSE: {train_rmse:.2f}")
    print(f"  R² Score: {train_r2:.4f}")
    
    print(f"\nTest Metrics:")
    print(f"  MAE: {test_mae:.2f}")
    print(f"  RMSE: {test_rmse:.2f}")
    print(f"  R² Score: {test_r2:.4f}")
    
    # Save model and encoders
    print("\nSaving model and encoders...")
    with MODEL_PATH.open('wb') as f:
        pickle.dump(model, f)
    
    with LABEL_ENCODERS_PATH.open('wb') as f:
        pickle.dump(label_encoders, f)
    
    with FEATURE_COLUMNS_PATH.open('wb') as f:
        pickle.dump(feature_columns, f)
    
    print("\nModel training completed! Files saved:")
    print("  - model.pkl")
    print("  - label_encoders.pkl")
    print("  - feature_columns.pkl")

if __name__ == "__main__":
    train_model()
