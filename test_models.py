"""Test script to verify models can be loaded"""
import os
import joblib

print("="*50)
print("Testing Model Loading")
print("="*50)

# Check if files exist
RF_PATH = "models/beam_rf_model.pkl"
MLP_PATH = "models/beam_mlp_model.h5"
SCALER_PATH = "models/scaler.pkl"

print(f"\n📁 Checking files:")
print(f"  RF Model: {os.path.exists(RF_PATH)} - {RF_PATH}")
print(f"  MLP Model: {os.path.exists(MLP_PATH)} - {MLP_PATH}")
print(f"  Scaler: {os.path.exists(SCALER_PATH)} - {SCALER_PATH}")

# Test loading RF model
print(f"\n🌲 Loading Random Forest model...")
try:
    rf_model = joblib.load(RF_PATH)
    print(f"  ✅ RF Model loaded: {type(rf_model)}")
    print(f"  ✅ RF Model has {rf_model.n_estimators} estimators")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Test loading scaler
print(f"\n📏 Loading Scaler...")
try:
    scaler = joblib.load(SCALER_PATH)
    print(f"  ✅ Scaler loaded: {type(scaler)}")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Test loading MLP model (requires TensorFlow)
print(f"\n🧠 Loading MLP model (this will load TensorFlow)...")
try:
    import tensorflow as tf
    from tensorflow import keras
    print(f"  ✅ TensorFlow version: {tf.__version__}")
    
    mlp_model = keras.models.load_model(MLP_PATH)
    print(f"  ✅ MLP Model loaded: {type(mlp_model)}")
    print(f"  ✅ Model summary:")
    mlp_model.summary()
except Exception as e:
    print(f"  ❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*50)
print("Test Complete")
print("="*50)

