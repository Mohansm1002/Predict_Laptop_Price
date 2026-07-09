# 💻 Laptop Price Prediction Project

A machine learning web application that predicts laptop prices based on specifications using Streamlit as the frontend and Python as the backend.

## 🚀 Features

- **Interactive Web Interface**: User-friendly Streamlit app for easy price prediction
- **Machine Learning Model**: Random Forest Regressor trained on laptop specifications
- **Comprehensive Feature Engineering**: Extracts meaningful features from raw data
- **Real-time Predictions**: Get instant price estimates based on selected specifications

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

## 🛠️ Installation

1. **Clone or download this repository**

2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Dataset

The project uses `laptop_data.csv` which contains laptop specifications including:
- Company, Type, Screen Size
- Screen Resolution, CPU, RAM
- Memory/Storage, GPU, Operating System
- Weight, Price (target variable)

## 🎯 Usage

### Step 1: Train the Model

First, train the machine learning model:

```bash
python train_model.py
```

This will:
- Load and preprocess the dataset
- Train a Random Forest Regressor model
- Evaluate the model performance
- Save the model and encoders to:
  - `model.pkl`
  - `label_encoders.pkl`
  - `feature_columns.pkl`

### Step 2: Run the Streamlit App

Launch the web application:

```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

### Step 3: Make Predictions

1. Use the sidebar to select laptop specifications:
   - Company and Type
   - Screen size and resolution
   - RAM and Storage
   - CPU and GPU details
   - Operating System
   - Weight

2. Click the **"🔮 Predict Price"** button

3. View the predicted price in the main area

## 📁 Project Structure

```
Laptop-prize-prediction-main/
│
├── laptop_data.csv          # Dataset file
├── train_model.py           # Model training script
├── app.py                   # Streamlit frontend application
├── requirements.txt         # Python dependencies
├── README.md               # This file
│
├── model.pkl               # Trained model (generated after training)
├── label_encoders.pkl      # Label encoders (generated after training)
└── feature_columns.pkl     # Feature columns (generated after training)
```

## 🔧 Model Details

- **Algorithm**: Random Forest Regressor
- **Features Used**:
  - Categorical: Company, Type, OS, CPU Brand/Type, Storage Type, GPU Brand
  - Numerical: Screen Size, RAM, Weight, CPU Speed, Storage Size
  - Engineered: Screen Resolution (width/height), IPS Panel, Touchscreen, Dedicated GPU, Hybrid Storage

- **Preprocessing**:
  - Feature extraction from text fields (CPU, GPU, Memory, etc.)
  - Label encoding for categorical variables
  - Handling of missing values

## 📈 Model Performance

After training, the model will display:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## 🎨 Features of the Web App

- **Interactive Sidebar**: Easy-to-use input controls
- **Real-time Specifications Display**: View all selected specs in a table
- **Price Prediction**: Instant price estimates
- **Data Preview**: View sample data from the dataset

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements.

## 📝 License

This project is open source and available for educational purposes.

## ⚠️ Note

- The model predictions are estimates based on historical data
- Actual market prices may vary
- The model should be retrained periodically with updated data for better accuracy

## 🐛 Troubleshooting

**Issue**: Model files not found
- **Solution**: Run `python train_model.py` first to generate the model files

**Issue**: Streamlit not found
- **Solution**: Install Streamlit using `pip install streamlit`

**Issue**: Import errors
- **Solution**: Make sure all dependencies are installed: `pip install -r requirements.txt`

---

Made with ❤️ using Streamlit and Python

