# 🌾 AI Crop Yield Predictor 

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-2E7D32)
![Accuracy](https://img.shields.io/badge/Accuracy-98.11%25-success)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Frontend](https://img.shields.io/badge/Frontend-HTML/CSS/JS-orange)

## 📌 Project Overview
The **AI Crop Yield Predictor** is a data-driven Machine Learning web application designed to help farmers and agricultural stakeholders forecast crop yields accurately. By analyzing multiple environmental and agricultural parameters, this tool removes uncertainty, enabling optimized resource allocation (water, fertilizer) and better financial planning.

## ✨ Key Features
- **Single Prediction Mode:** Manually input farm parameters (crop type, area, rainfall, fertilizer, etc.) to get an instant yield forecast.
- **Batch Prediction Mode:** Upload a `.csv` dataset to process and analyze multiple predictions simultaneously.
- **Dynamic Feature Importance:** Interactive visualizations (powered by Chart.js) that show exactly *which* factors (e.g., rainfall vs. fertilizer) drove the model's prediction for your specific input.
- **High Accuracy:** Powered by a highly optimized Random Forest Regressor achieving **98.11%** accuracy.

## 🛠️ Technology Stack
**Frontend:**
- HTML5, CSS3, Vanilla JavaScript
- Chart.js (for real-time, interactive data visualization)

**Backend & Machine Learning:**
- Python 3.x
- Flask / FastAPI (REST API framework)
- Scikit-Learn (Random Forest Regressor)
- Pandas & NumPy (Data manipulation)

## 📊 Dataset Information
The model is trained on a comprehensive Indian agricultural dataset (`crop_yield.csv`) containing:
- **Total Records:** 19,689 rows
- **Coverage:** 55 distinct crops across 30 states.
- **Input Features (8):** - *Categorical:* Crop Type, Season, State
  - *Numerical:* Crop Year, Area (Hectares), Annual Rainfall (mm), Fertilizer (kg), Pesticide (units)
- **Target Variable:** Yield (derived from Production / Area to prevent data leakage).

## 🧠 Machine Learning Model Performance
After evaluating Linear Regression, Decision Trees, and Gradient Boosting, the **Random Forest Regressor** was selected for its superior ability to handle non-linear agricultural patterns and prevent overfitting.
- **R-squared ($R^2$):** 0.9811 (Explains 98.11% of the variance in crop yield).
- **RMSE:** 123.07 (Highly robust given the massive scale of perennial crop yields like coconuts and sugarcane in the dataset).

## 📁 Project Structure
```text
/AI-Crop-Yield-Predictor
│
├── /backend
│   ├── app.py              # Flask/FastAPI server & API endpoints
│   ├── train.py            # ML training script to generate the model
│   └── model.pkl           # Saved Random Forest model
│
├── /frontend
│   ├── index.html          # Main web interface
│   ├── style.css           # UI styling
│   └── app.js              # API integration and Chart.js logic
│
├── /data
│   └── crop_yield.csv      # Training dataset
│
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
🚀 Installation & Setup (Local Development)
1. Clone the repository:

Bash
git clone [https://github.com/your-username/AI-Crop-Yield-Predictor.git](https://github.com/your-username/AI-Crop-Yield-Predictor.git)
cd AI-Crop-Yield-Predictor
2. Setup the Python Backend:

Bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r ../requirements.txt
3. Run the Backend Server:

Bash
python app.py
4. Run the Frontend:
Since the frontend uses standard HTML/JS, simply open frontend/index.html in your browser. (Note: Ensure the BACKEND_URL in app.js matches your local server address, e.g., http://localhost:5000).

🔌 API Endpoints
GET /health : Checks if the backend server and ML model are running.

POST /predict : Accepts JSON payload of farm parameters; returns predicted yield and feature importance scores.

POST /upload : Accepts multipart form-data (.csv file); returns batch analytics.

🔮 Future Roadmap
[ ] Add advanced input validation (e.g., rainfall bounds checking).

[ ] Implement multi-year forecasting capabilities.

[ ] Integrate real-time weather APIs for temperature and humidity.

[ ] Expand visualizations to include Partial Dependence Plots (PDP).

🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
