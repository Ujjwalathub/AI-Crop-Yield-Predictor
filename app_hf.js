// Backend URL configuration - use relative URL for deployment flexibility
const BACKEND_URL = '';  // Empty string means use current domain/port

// Check if backend is running on page load
document.addEventListener('DOMContentLoaded', async () => {
    try {
        const response = await fetch(`${BACKEND_URL}/health`);
        if (response.ok) {
            const health = await response.json();
            if (health.model_trained) {
                console.log('✅ Backend is running and model is trained');
                if (health.model_accuracy) {
                    // Update model accuracy display
                    const accuracyElements = document.querySelectorAll('.metric-box .highlight-text');
                    if (accuracyElements.length > 1) {
                        accuracyElements[1].innerText = (health.model_accuracy * 100).toFixed(2) + '%';
                    }
                }
            }
        }
    } catch (error) {
        console.warn('⚠️ Backend not running yet. Make sure to start app.py');
    }
});

// 1. Handle Single Prediction Form
document.getElementById('predictForm').addEventListener('submit', async (e) => {
    e.preventDefault(); // Prevent page reload

    // Gather form data
    const requestData = {
        crop: document.getElementById('crop').value,
        state: document.getElementById('state').value,
        season: document.getElementById('season').value,
        area: parseFloat(document.getElementById('area').value),
        rainfall: parseFloat(document.getElementById('rainfall').value),
        fertilizer: parseFloat(document.getElementById('fertilizer').value),
        pesticide: parseFloat(document.getElementById('pesticide').value)
    };

    try {
        // Send data to backend API
        const response = await fetch(`${BACKEND_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestData)
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Prediction failed');
        }

        const result = await response.json();

        // Show Results Section
        document.getElementById('resultsSection').style.display = 'block';
        document.getElementById('yieldResult').innerText = result.predicted_yield.toFixed(2) + ' units';
        document.getElementById('accuracyResult').innerText = (result.model_accuracy * 100).toFixed(2) + '%';
        
        // Update performance stats with input information
        document.getElementById('performanceStats').innerHTML = `
            <strong>Your Input:</strong><br>
            🌾 Crop: ${result.input_features['Crop']}<br>
            📍 State: ${result.input_features['State']}<br>
            🌤️ Season: ${result.input_features['Season']}<br><br>
            <strong>Model Prediction:</strong> ${result.predicted_yield.toFixed(2)} units<br>
            <strong>Confidence:</strong> ${(result.model_accuracy * 100).toFixed(1)}% R² Score
        `;

        // Display user's input values instead of generic features
        renderInputChart(result.input_features);

    } catch (error) {
        console.error("Error making prediction:", error);
        alert("❌ " + error.message + "\n\nMake sure your Python backend is running: python app.py");
    }
});

// 2. Handle CSV Upload
document.getElementById('uploadForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById('csvFile');
    const statusMsg = document.getElementById('uploadStatus');

    if (fileInput.files.length === 0) return;

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);

    statusMsg.innerText = "Uploading and analyzing...";
    statusMsg.style.color = "blue";

    try {
        const response = await fetch(`${BACKEND_URL}/upload`, {
            method: 'POST',
            body: formData // Note: Do NOT set Content-Type header when sending FormData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Upload failed');
        }

        const result = await response.json();
        statusMsg.innerHTML = `
            <strong style="color: green; font-size: 1.1rem;">✅ Batch Analysis Complete!</strong><br><br>
            <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1rem; margin-top: 1rem;">
                <div style="text-align: center; padding: 1rem; background: #e8f5e9; border-radius: 8px;">
                    <strong>Total Records</strong><br>
                    <span style="font-size: 1.3rem; color: #2E7D32;">${result.total_records}</span>
                </div>
                <div style="text-align: center; padding: 1rem; background: #e8f5e9; border-radius: 8px;">
                    <strong>Average Yield</strong><br>
                    <span style="font-size: 1.3rem; color: #2E7D32;">${result.average_yield.toFixed(2)}</span>
                </div>
                <div style="text-align: center; padding: 1rem; background: #e8f5e9; border-radius: 8px;">
                    <strong>Model Accuracy</strong><br>
                    <span style="font-size: 1.3rem; color: #2E7D32;">${(result.model_accuracy * 100).toFixed(1)}%</span>
                </div>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem;">
                <div style="padding: 1rem; background: #f0f0f0; border-radius: 8px;">
                    <strong>Max Yield:</strong> ${result.max_yield.toFixed(2)}
                </div>
                <div style="padding: 1rem; background: #f0f0f0; border-radius: 8px;">
                    <strong>Min Yield:</strong> ${result.min_yield.toFixed(2)}
                </div>
            </div>
        `;
        statusMsg.style.color = "green";
        
    } catch (error) {
        statusMsg.innerText = "❌ " + error.message;
        statusMsg.style.color = "red";
    }
});

// 3. Render Chart.js Graphs
let featureChart = null;

function renderInputChart(inputFeatures) {
    const ctx = document.getElementById('featureChart').getContext('2d');
    
    // Destroy previous chart if it exists
    if (featureChart) {
        featureChart.destroy();
    }

    // Prepare data for chart - numeric values only
    const numericKeys = Object.keys(inputFeatures).filter(key => 
        typeof inputFeatures[key] === 'number'
    );
    const numericValues = numericKeys.map(key => inputFeatures[key]);

    // Normalize values for better visualization
    const maxValue = Math.max(...numericValues);
    const normalizedValues = numericValues.map(val => (val / maxValue) * 100);

    featureChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: numericKeys.map(key => key.split(' ')[0]),
            datasets: [{
                label: 'Normalized Input Values (%)',
                data: normalizedValues,
                backgroundColor: '#4CAF50',
                borderColor: '#2E7D32',
                borderWidth: 2,
                borderRadius: 5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: { display: true, text: 'Normalized %' }
                }
            },
            plugins: {
                legend: { display: true, position: 'top' },
                title: { display: true, text: '📊 Your Input Features (Normalized)', font: { size: 14 } }
            }
        }
    });
}
