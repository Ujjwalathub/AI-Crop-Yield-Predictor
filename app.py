from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import os
from werkzeug.utils import secure_filename
import pickle
import webbrowser
import threading
import time

# Import from Hugging Face Hub
try:
    from huggingface_hub import hf_hub_download, login
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("⚠️ huggingface_hub not installed. Will train model locally.")

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend access

# Configuration
UPLOAD_FOLDER = r'E:\archive\uploads'
ALLOWED_EXTENSIONS = {'csv'}
MODEL_CACHE = r'E:\archive\model_cache'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_CACHE, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variable to store the trained model
pipeline = None
feature_names = None
r2 = None

# Hugging Face model configuration
HF_REPO_ID = "donotrunup/crop-yield-predictor"
HF_MODEL_FILE = "crop_yield_model.pkl"

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model_from_huggingface():
    """Load the pre-trained model from Hugging Face Hub"""
    global pipeline, feature_names, r2
    
    if not HF_AVAILABLE:
        print("⚠️ huggingface_hub not available, training locally instead")
        return train_model_locally()
    
    try:
        print(f"📥 Loading model from Hugging Face: {HF_REPO_ID}")
        
        # Download model from Hugging Face Hub
        model_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_MODEL_FILE,
            cache_dir=MODEL_CACHE,
            force_download=False
        )
        
        # Load the model
        with open(model_path, 'rb') as f:
            pipeline = pickle.load(f)
        
        print(f"✓ Model loaded from Hugging Face!")
        
        # Set feature names and R² score
        categorical_features = ['Crop', 'Season', 'State']
        numerical_features = ['Crop_Year', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
        
        cat_encoder = pipeline.named_steps['preprocessor'].named_transformers_['cat']
        cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
        feature_names = np.concatenate([numerical_features, cat_feature_names])
        
        # Default R² score (from training)
        r2 = 0.9811
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to load from Hugging Face: {e}")
        print("Falling back to local training...")
        return train_model_locally()

def train_model_locally():
    """Train the Random Forest model on the crop yield dataset (fallback)"""
    global pipeline, feature_names, r2
    
    print("🏋️ Training Random Forest model locally...")
    
    # Load and clean data
    df = pd.read_csv(r"E:\archive\crop_yield.csv")
    for col in ['Crop', 'Season', 'State']:
        if df[col].dtype == 'object':
            df[col] = df[col].str.strip()
    
    X = df.drop(columns=['Yield', 'Production'])
    y = df['Yield']
    
    categorical_features = ['Crop', 'Season', 'State']
    numerical_features = ['Crop_Year', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
    
    # Build Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ])
    
    # Create Random Forest Pipeline
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('model', rf_model)])
    
    # Train
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"✓ Model trained locally! R² Score: {r2:.4f}")
    
    # Extract feature names for importance calculation
    cat_encoder = pipeline.named_steps['preprocessor'].named_transformers_['cat']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
    feature_names = np.concatenate([numerical_features, cat_feature_names])
    
    return True

@app.route('/predict', methods=['POST'])
def predict():
    """
    Single prediction endpoint
    Expected JSON format:
    {
        "crop": "Rice",
        "state": "Kerala",
        "season": "Kharif",
        "area": 1.5,
        "rainfall": 2000,
        "fertilizer": 500,
        "pesticide": 100
    }
    """
    if pipeline is None:
        return jsonify({"error": "Model not trained"}), 500
    
    try:
        data = request.get_json()
        print(f"\n📥 RECEIVED JSON INPUT FROM FRONTEND:")
        print(f"   {data}\n")
        
        # Validate required fields
        required_fields = ['crop', 'state', 'season', 'area', 'rainfall', 'fertilizer', 'pesticide']
        if not all(field in data for field in required_fields):
            return jsonify({"error": "Missing required fields"}), 400
        
        # Create DataFrame with the input
        input_df = pd.DataFrame({
            'Crop': [data['crop']],
            'Season': [data['season']],  # Use season from frontend
            'State': [data['state']],
            'Crop_Year': [2020],  # Use last year of training data for realistic predictions
            'Area': [float(data['area'])],
            'Annual_Rainfall': [float(data['rainfall'])],
            'Fertilizer': [float(data['fertilizer'])],
            'Pesticide': [float(data['pesticide'])]
        })
        
        # Make prediction
        predicted_yield = pipeline.predict(input_df)[0]
        print(f"🔮 PREDICTION MADE: {predicted_yield:.2f} units\n")
        
        # Return user's input values instead of global feature importances
        # This shows what the user entered
        input_features = {
            'Crop': data['crop'],
            'State': data['state'],
            'Season': data['season'].strip(),
            'Area (Hectares)': float(data['area']),
            'Rainfall (mm)': float(data['rainfall']),
            'Fertilizer (kg)': float(data['fertilizer']),
            'Pesticide (kg)': float(data['pesticide'])
        }
        
        response_json = {
            "predicted_yield": float(predicted_yield),
            "input_features": input_features,
            "model_accuracy": float(r2)
        }
        
        print(f"📤 SENDING JSON RESPONSE TO FRONTEND:")
        print(f"   {response_json}\n")
        
        return jsonify(response_json)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/upload', methods=['POST'])
def upload_csv():
    """
    Batch prediction endpoint
    Accepts a CSV file and returns predictions for all rows
    """
    if pipeline is None:
        return jsonify({"error": "Model not trained"}), 500
    
    try:
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": "Only CSV files allowed"}), 400
        
        # Save and process file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read CSV
        df = pd.read_csv(filepath)
        
        # Clean data
        for col in ['Crop', 'Season', 'State']:
            if col in df.columns and df[col].dtype == 'object':
                df[col] = df[col].str.strip()
        
        # Make predictions
        try:
            predictions = pipeline.predict(df)
        except Exception as e:
            return jsonify({"error": f"Prediction failed: {str(e)}"}), 400
        
        # Calculate statistics
        average_yield = float(np.mean(predictions))
        max_yield = float(np.max(predictions))
        min_yield = float(np.min(predictions))
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            "total_records": len(predictions),
            "average_yield": average_yield,
            "max_yield": max_yield,
            "min_yield": min_yield,
            "model_accuracy": float(r2)
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "running",
        "model_trained": pipeline is not None,
        "model_accuracy": float(r2) if r2 is not None else None
    })

@app.route('/', methods=['GET'])
def home():
    """Root endpoint with API documentation"""
    return jsonify({
        "name": "Crop Yield Predictor API",
        "version": "1.0",
        "endpoints": {
            "/predict": "POST - Single prediction with JSON payload",
            "/upload": "POST - Batch predictions with CSV file",
            "/health": "GET - Health check"
        },
        "model_status": "trained" if pipeline is not None else "not trained"
    })

if __name__ == '__main__':
    # Load model from Hugging Face (or train locally as fallback)
    load_model_from_huggingface()
    
    # Function to open browser after server starts
    def open_browser():
        """Open the frontend in the default browser after a short delay"""
        time.sleep(2)  # Wait 2 seconds for Flask to start
        
        # Try to open local frontend file, fallback to Flask root
        frontend_path = r'E:\archive\crop-yield-frontend\index.html'
        
        try:
            if os.path.exists(frontend_path):
                # Open the HTML file directly
                webbrowser.open(f'file:///{frontend_path.replace(chr(92), "/")}')
                print(f"✓ Opening frontend: {frontend_path}")
            else:
                # Fallback to Flask server root
                webbrowser.open('http://localhost:5000')
                print("✓ Opening Flask server at http://localhost:5000")
        except Exception as e:
            print(f"⚠️ Could not auto-open browser: {e}")
    
    # Start browser in background thread
    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()
    
    print("\n" + "="*50)
    print("🌾 Crop Yield Predictor - Backend Started")
    print("="*50)
    print("✓ Flask API running at http://localhost:5000")
    print(f"✓ Model: {HF_REPO_ID}")
    print("✓ Frontend opening in browser...")
    print("="*50 + "\n")
    
    # Run Flask app
    app.run(debug=True, host='localhost', port=5000, use_reloader=False)
