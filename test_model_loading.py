"""Test script to simulate Flask model loading"""
import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the load functions from app
from app import load_models, load_tensorflow, mlp_model, rf_model, scaler

print("="*60)
print("Testing Model Loading (Flask App Style)")
print("="*60)

print("\n1. Testing TensorFlow loading...")
try:
    tf, keras = load_tensorflow()
    print(f"   ✅ TensorFlow {tf.__version__} loaded")
except Exception as e:
    print(f"   ❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n2. Testing model loading...")
try:
    load_models()
    print("\n3. Checking loaded models...")
    print(f"   RF Model: {'✅ Loaded' if rf_model is not None else '❌ Not loaded'}")
    print(f"   MLP Model: {'✅ Loaded' if mlp_model is not None else '❌ Not loaded'}")
    print(f"   Scaler: {'✅ Loaded' if scaler is not None else '❌ Not loaded'}")
    
    if mlp_model is None:
        print("\n❌ MLP model failed to load. Check error messages above.")
        sys.exit(1)
    else:
        print(f"\n✅ All models loaded successfully!")
        print(f"   MLP Model type: {type(mlp_model)}")
        
except Exception as e:
    print(f"\n❌ Error during model loading: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("Test Complete - All models loaded!")
print("="*60)

