Write-Host "Installing dependencies..."
pip install -r requirements.txt

Write-Host "Running EDA..."
python src/eda.py

Write-Host "Training Model..."
python src/train.py

Write-Host "Project setup complete. To run the app use: streamlit run app.py"
