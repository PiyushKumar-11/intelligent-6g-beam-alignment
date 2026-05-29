# Models Directory

Place your trained model files here:

1. **beam_rf_model.pkl** - Random Forest model (saved with `joblib.dump(rf, "beam_rf_model.pkl")`)
2. **beam_mlp_model.h5** - Neural Network model (saved with `model.save("beam_mlp_model.h5")`)
3. **scaler.pkl** - StandardScaler for preprocessing (saved with `joblib.dump(scaler, "scaler.pkl")`)

## How to Transfer Models from Google Colab

1. **Download from Colab:**
   ```python
   from google.colab import files
   files.download('beam_rf_model.pkl')
   files.download('beam_mlp_model.h5')
   files.download('scaler.pkl')
   ```

2. **Or save to Google Drive and download:**
   ```python
   # Save to drive
   !cp beam_rf_model.pkl /content/drive/MyDrive/
   !cp beam_mlp_model.h5 /content/drive/MyDrive/
   !cp scaler.pkl /content/drive/MyDrive/
   ```

3. **Copy files to this directory:**
   - Copy the downloaded files to: `mahaveer/models/`

## File Structure Should Be:
```
models/
├── beam_rf_model.pkl
├── beam_mlp_model.h5
└── scaler.pkl
```

