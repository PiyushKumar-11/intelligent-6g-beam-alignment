from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import joblib
import os


tf = None
keras = None

app = Flask(__name__)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
RF_MODEL_PATH = os.path.join(MODEL_DIR, "beam_rf_model.pkl")
MLP_MODEL_PATH = os.path.join(MODEL_DIR, "beam_mlp_model.h5")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")


rf_model = None
mlp_model = None
scaler = None

def load_tensorflow():
    """Lazy load TensorFlow/Keras only when needed to avoid startup delays"""
    global tf, keras
    if tf is None or keras is None:
        print("⏳ Loading TensorFlow (this may take a moment)...")
        import tensorflow as tf_module
        from tensorflow import keras as keras_module
        tf = tf_module
        keras = keras_module
        print("✅ TensorFlow loaded")
    return tf, keras

def load_models():
    """Load models and scaler if not already loaded"""
    global rf_model, mlp_model, scaler
    
    
    if not os.path.exists(RF_MODEL_PATH):
        print(f"⚠️ Warning: Random Forest model not found at {RF_MODEL_PATH}")
    elif rf_model is None:
        try:
            print(f"📂 Loading Random Forest model from {RF_MODEL_PATH}...")
            rf_model = joblib.load(RF_MODEL_PATH)
            print("✅ Random Forest model loaded")
        except Exception as e:
            print(f"❌ Error loading Random Forest model: {e}")
            rf_model = None
    
    if not os.path.exists(MLP_MODEL_PATH):
        print(f"⚠️ Warning: MLP model not found at {MLP_MODEL_PATH}")
        print(f"   Current working directory: {os.getcwd()}")
        print(f"   File exists check: {os.path.exists(MLP_MODEL_PATH)}")
    elif mlp_model is None:
        try:
            print(f"📂 Loading MLP model from {MLP_MODEL_PATH}...")
            print(f"   File exists: {os.path.exists(MLP_MODEL_PATH)}")
            print(f"   File size: {os.path.getsize(MLP_MODEL_PATH) / 1024:.2f} KB")
            
            print("   Loading TensorFlow...")
            _, keras_module = load_tensorflow()
            print("   TensorFlow loaded, now loading model...")
          
            loaded_model = keras_module.models.load_model(MLP_MODEL_PATH, compile=False)
            
            mlp_model = loaded_model
            print(f"✅ MLP Neural Network model loaded successfully")
            print(f"   Model type: {type(mlp_model)}")
            print(f"   Model verified: {mlp_model is not None}")
        except Exception as e:
            print(f"❌ Error loading MLP model: {e}")
            print(f"   Error type: {type(e).__name__}")
            import traceback
            print("   Full traceback:")
            traceback.print_exc()
            mlp_model = None
    
    if not os.path.exists(SCALER_PATH):
        print(f"⚠️ Warning: Scaler not found at {SCALER_PATH}")
    elif scaler is None:
        try:
            print(f"📂 Loading scaler from {SCALER_PATH}...")
            scaler = joblib.load(SCALER_PATH)
            print("✅ Scaler loaded")
        except Exception as e:
            print(f"❌ Error loading scaler: {e}")
            scaler = None


FEATURES = [
    'user_x_m', 'user_y_m', 'user_z_m', 'user_speed_mps', 'user_heading_deg',
    'dist_to_bs_m', 'az_deg', 'el_deg', 'rx_power_dbm', 'snr_db',
    'csi_mean', 'csi_max',
    'lidar_nearest_m', 'lidar_mean_dist_m', 'lidar_std_dist_m', 'lidar_density_within_5m',
    'lidar_close_obstacles_count',
    'radar_num_detections', 'radar_min_range_m', 'radar_max_range_m',
    'radar_mean_rcs_db', 'radar_mean_rel_vel_mps'
]

@app.route('/')
def index():
    """Render the main UI page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        
        load_models()
        
        
        missing = []
        if rf_model is None:
            missing.append('Random Forest model')
        if mlp_model is None:
            missing.append('Neural Network model')
        if scaler is None:
            missing.append('Scaler')
        
        if missing:
            error_msg = f"Models not loaded: {', '.join(missing)}. "
            error_msg += "Please check the console for loading errors. "
            error_msg += f"Expected files: {RF_MODEL_PATH}, {MLP_MODEL_PATH}, {SCALER_PATH}"
            return jsonify({
                'error': error_msg
            }), 500
        
        
        data = request.get_json()
        
        
        input_features = []
        for feature in FEATURES:
            value = data.get(feature)
            if value is None:
                return jsonify({
                    'error': f'Missing feature: {feature}'
                }), 400
            try:
                input_features.append(float(value))
            except (ValueError, TypeError):
                return jsonify({
                    'error': f'Invalid value for {feature}: {value}'
                }), 400
        
       
        X = np.array(input_features).reshape(1, -1)
        
        
        rf_pred = rf_model.predict(X)[0]
        rf_proba = rf_model.predict_proba(X)[0]
        rf_confidence = float(rf_proba[rf_pred]) * 100
        rf_top3 = np.argsort(rf_proba)[-3:][::-1]
        rf_top3_probs = rf_proba[rf_top3] * 100
        
        
        X_scaled = scaler.transform(X)
        mlp_proba = mlp_model.predict(X_scaled, verbose=0)[0]
        mlp_pred = int(np.argmax(mlp_proba))
        mlp_confidence = float(mlp_proba[mlp_pred]) * 100
        mlp_top3 = np.argsort(mlp_proba)[-3:][::-1]
        mlp_top3_probs = mlp_proba[mlp_top3] * 100
        
        
        response = {
            'success': True,
            'predictions': {
                'random_forest': {
                    'beam_index': int(rf_pred),
                    'confidence': round(rf_confidence, 2),
                    'top3_beams': [int(b) for b in rf_top3],
                    'top3_confidences': [round(float(p), 2) for p in rf_top3_probs]
                },
                'neural_network': {
                    'beam_index': mlp_pred,
                    'confidence': round(mlp_confidence, 2),
                    'top3_beams': [int(b) for b in mlp_top3],
                    'top3_confidences': [round(float(p), 2) for p in mlp_top3_probs]
                }
            },
            'model_info': {
                'rf_accuracy': '98.89%',
                'mlp_accuracy': '85.08%',
                'rf_latency': '~0.093 ms',
                'mlp_latency': '~0.135 ms'
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'error': f'Prediction error: {str(e)}'
        }), 500

@app.route('/features', methods=['GET'])
def get_features():
    """Return feature information"""
    return jsonify({
        'features': FEATURES,
        'count': len(FEATURES)
    })

if __name__ == '__main__':
    # Create models directory if it doesn't exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    print("\n" + "="*50)
    print("🚀 6G Beam Alignment Prediction API")
    print("="*50)
    print("\n📝 Note: Make sure model files are in the models/ directory:")
    print("   - beam_rf_model.pkl")
    print("   - beam_mlp_model.h5")
    print("   - scaler.pkl")
    print("\n💡 Models will be loaded on first prediction request")
    print("   (TensorFlow will load lazily to avoid startup delays)")
    print("\n🌐 Starting server on http://localhost:5000")
    print("="*50 + "\n")
    
    # Don't load models on startup - load them on first request instead
    # This avoids TensorFlow import delays at startup
    app.run(debug=True, host='0.0.0.0', port=5000)

