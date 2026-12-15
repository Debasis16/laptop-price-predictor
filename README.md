# Laptop Price Predictor

A machine learning web app that estimates a laptop's price from its specifications. Pick the brand, RAM, CPU, GPU, storage, screen details and OS, and the app returns a predicted price instantly.

**Live demo:** <add your deployed link here>

## Features
- Predicts price from 12 inputs: brand, type, RAM, weight, touchscreen, IPS panel, screen size, resolution, CPU, HDD, SSD, GPU and OS
- Compares 12+ regression models and keeps the best-performing ensemble
- Simple Streamlit interface for real-time predictions
- Docker and Procfile included for easy deployment

## Tech Stack
Python · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · Seaborn · Streamlit · Docker

## Dataset
`laptop_data.csv` has about 1,300 laptop listings with company, type, screen resolution, CPU, RAM, storage, GPU, OS, weight and price.

## Approach
1. **Data cleaning:** removed unit strings (GB, kg), fixed data types, and checked for duplicates and nulls.
2. **Feature engineering:**
   - Extracted `Touchscreen` and `IPS` flags from the screen resolution text
   - Computed **PPI** (pixels per inch) from resolution and screen size
   - Parsed mixed storage strings (for example `128GB SSD + 1TB HDD`) into separate `HDD` and `SSD` columns
   - Grouped CPU into Intel Core i3/i5/i7, other Intel, or AMD, and grouped GPU and OS into brand-level categories
3. **Target transformation:** applied `log(Price)` to reduce skew, then reversed it with `exp()` at prediction time.
4. **Modeling:** a Scikit-learn `Pipeline` with `ColumnTransformer` and `OneHotEncoder`, tested with the models below.
5. **Evaluation:** 85/15 train-test split, scored by R² and MAE.

## Results
| Model | R² | MAE (log scale) |
|---|---|---|
| Linear Regression | 0.807 | 0.210 |
| Ridge | 0.813 | 0.209 |
| Decision Tree | 0.847 | 0.181 |
| Gradient Boosting | 0.882 | 0.159 |
| XGBoost | 0.881 | 0.165 |
| Random Forest | 0.887 | 0.159 |
| Voting Ensemble | **0.890** | **0.158** |

## Project Structure
```
├── app.py                          # Streamlit app
├── laptop-price-predictor.ipynb    # EDA, feature engineering, model training
├── laptop_data.csv                 # Dataset
├── pipe.pkl                        # Trained model pipeline
├── df.pkl                          # Cleaned data (used for dropdown options)
├── requirements.txt
├── Dockerfile
├── Procfile
└── setup.sh
```

## Run Locally
```bash
git clone https://github.com/<your-username>/laptop-price-predictor.git
cd laptop-price-predictor
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501.

## Run with Docker
```bash
docker build -t laptop-price-predictor .
docker run -p 8501:8501 laptop-price-predictor
```

## Future Improvements
- Hyperparameter tuning with cross-validation
- Add more recent laptop data
- Show a price range instead of a single value
- Expose the model through a FastAPI endpoint
