# 6G Beam Alignment Prediction System

A web-based application for predicting optimal beam indices in 6G communication systems using machine learning models (Random Forest and Neural Networks).

## 🎯 Features

- **Dual Model Prediction**: Uses both Random Forest (98.89% accuracy) and Neural Network (85.08% accuracy) models
- **Real-time Inference**: Fast prediction with low latency (~0.1ms)
- **Top-3 Beam Recommendations**: Shows top 3 most likely beam indices with confidence scores
- **Modern UI**: Beautiful, responsive web interface
- **RESTful API**: Easy integration with other systems

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Trained model files (from your notebook):
  - `beam_rf_model.pkl` (Random Forest model)
  - `beam_mlp_model.h5` (Neural Network model)
  - `scaler.pkl` (StandardScaler for preprocessing)

### Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd mahaveer
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On Linux/Mac:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare model files:**
   - Copy your trained models from Google Colab to a `models/` directory:
     ```
     models/
     ├── beam_rf_model.pkl
     ├── beam_mlp_model.h5
     └── scaler.pkl
     ```
   - Or run your notebook locally and ensure models are saved in the `models/` directory

5. **Run the application:**
   ```bash
   python app.py
   ```

6. **Open your browser:**
   Navigate to `http://localhost:5000`

## 📁 Project Structure

```
project1/
├── app.py                 # Flask backend application
├── templates/
│   └── index.html         # Frontend UI
├── models/                # Model files directory (create this)
│   ├── beam_rf_model.pkl
│   ├── beam_mlp_model.h5
│   └── scaler.pkl
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🔧 API Endpoints

### POST `/predict`
Predicts beam index from input features.

**Request Body:**
```json
{
  "user_x_m": 10.5,
  "user_y_m": 5.2,
  "user_z_m": 1.5,
  "user_speed_mps": 2.3,
  "user_heading_deg": 45.0,
  "dist_to_bs_m": 25.8,
  "az_deg": 30.5,
  "el_deg": 15.2,
  "rx_power_dbm": -75.3,
  "snr_db": 25.7,
  "csi_mean": 0.85,
  "csi_max": 0.92,
  "lidar_nearest_m": 3.5,
  "lidar_mean_dist_m": 5.2,
  "lidar_std_dist_m": 1.8,
  "lidar_density_within_5m": 12.5,
  "lidar_close_obstacles_count": 3,
  "radar_num_detections": 5,
  "radar_min_range_m": 2.1,
  "radar_max_range_m": 15.5,
  "radar_mean_rcs_db": -10.5,
  "radar_mean_rel_vel_mps": 1.2
}
```

**Response:**
```json
{
  "success": true,
  "predictions": {
    "random_forest": {
      "beam_index": 23,
      "confidence": 95.5,
      "top3_beams": [23, 24, 22],
      "top3_confidences": [95.5, 3.2, 1.1]
    },
    "neural_network": {
      "beam_index": 23,
      "confidence": 87.3,
      "top3_beams": [23, 24, 25],
      "top3_confidences": [87.3, 8.5, 2.1]
    }
  },
  "model_info": {
    "rf_accuracy": "98.89%",
    "mlp_accuracy": "85.08%",
    "rf_latency": "~0.093 ms",
    "mlp_latency": "~0.135 ms"
  }
}
```

### GET `/features`
Returns list of required input features.

## 🎨 UI Features

- **Input Form**: Organized sections for different sensor types
- **Sample Data Button**: Quickly fill form with sample values for testing
- **Visual Results**: 
  - Large beam index display
  - Confidence bars with percentages
  - Top-3 beam recommendations
- **Model Comparison**: Side-by-side comparison of both models
- **Responsive Design**: Works on desktop, tablet, and mobile devices

## 🔍 Input Features (22 total)

1. **User Position & Movement**: x, y, z coordinates, speed, heading
2. **Base Station**: distance, azimuth, elevation, RX power, SNR
3. **CSI**: mean and max values
4. **LiDAR**: nearest distance, mean/std distance, density, obstacle count
5. **Radar**: detections, min/max range, mean RCS, relative velocity

## 📊 Model Performance

- **Random Forest**: 98.89% accuracy, ~0.093 ms latency
- **Neural Network**: 85.08% accuracy, ~0.135 ms latency
- **Output**: Beam indices 0-63 (64 possible beams)

## 🛠️ Technology Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **ML Libraries**: scikit-learn, TensorFlow/Keras
- **Data Processing**: NumPy, Pandas

## 💡 Why Flask?

Flask was chosen over Node.js because:
- ✅ Direct integration with Python ML models (no conversion needed)
- ✅ Simpler deployment (single language stack)
- ✅ Better for ML/AI applications
- ✅ Native support for NumPy, Pandas, scikit-learn, TensorFlow
- ✅ Easier model loading and inference

## 🐛 Troubleshooting

**setuptools.build_meta error:**
- This is fixed by upgrading pip, setuptools, and wheel:
  ```bash
  python -m pip install --upgrade pip setuptools wheel
  ```
- Then install requirements: `pip install -r requirements.txt`

**Models not found error:**
- Ensure model files are in the `models/` directory
- Check file names match exactly: `beam_rf_model.pkl`, `beam_mlp_model.h5`, `scaler.pkl`

**Import errors:**
- Make sure virtual environment is activated
- Run `pip install -r requirements.txt` again

**Python 3.13 compatibility:**
- The updated requirements.txt uses TensorFlow 2.20.0+ which supports Python 3.13
- If you encounter issues, consider using Python 3.11 or 3.12

**Port already in use:**
- Change port in `app.py`: `app.run(port=5001)`

## 📝 Notes

- The application expects model files to be saved from your Jupyter notebook
- Make sure to save models in the correct format:
  - Random Forest: `joblib.dump(rf, "models/beam_rf_model.pkl")`
  - MLP: `model.save("models/beam_mlp_model.h5")`
  - Scaler: `joblib.dump(scaler, "models/scaler.pkl")`

## 📄 License

This project is for educational/research purposes.

