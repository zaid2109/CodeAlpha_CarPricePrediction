# Car Price Prediction with Machine Learning

This project implements a machine learning model to predict car prices based on various features like brand, year, mileage, fuel type, etc.

## Dataset

The dataset contains 301 car records with the following features:
- **Car_Name**: Name of the car
- **Year**: Manufacturing year
- **Selling_Price**: Selling price (target variable)
- **Present_Price**: Current market price
- **Driven_kms**: Kilometers driven
- **Fuel_Type**: Type of fuel (Petrol, Diesel, CNG)
- **Selling_type**: Seller type (Dealer, Individual)
- **Transmission**: Transmission type (Manual, Automatic)
- **Owner**: Number of previous owners

## Project Structure

```
├── car data.csv              # Original dataset
├── car_price_prediction.py   # Main analysis and model training script
├── predict_car_price.py      # Prediction script for new data
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── car_price_model.pkl      # Trained Random Forest model
├── scaler.pkl               # Feature scaler
├── label_encoders.pkl       # Categorical encoders
├── correlation_matrix.png   # Correlation heatmap
├── feature_distributions.png # Feature distribution plots
├── actual_vs_predicted.png  # Model performance visualization
└── feature_importance.png   # Feature importance plot
```

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Model and Generate Analysis

Run the main analysis script:

```bash
python car_price_prediction.py
```

This will:
- Load and preprocess the data
- Perform exploratory data analysis
- Train Linear Regression and Random Forest models
- Generate visualizations
- Save the best performing model (Random Forest)

### 2. Make Predictions

#### Single Car Prediction:

```bash
python predict_car_price.py
```

Choose option 1 and enter the car details when prompted.

#### Batch Prediction:

Choose option 2 and provide a CSV file with car data in the same format as the original dataset.

## Model Performance

The Random Forest model performed best with the following metrics:
- **R² Score**: 0.967 (96.7% variance explained)
- **RMSE**: 0.875 lakhs
- **MAE**: 0.580 lakhs

## Key Features

1. **Data Preprocessing**:
   - Feature engineering (car age calculation)
   - Brand extraction from car names
   - Categorical variable encoding
   - Feature scaling

2. **Models Trained**:
   - Linear Regression (baseline)
   - Random Forest Regressor (best performer)

3. **Visualizations**:
   - Correlation matrix heatmap
   - Feature distribution plots
   - Actual vs predicted price comparisons
   - Feature importance analysis

4. **Prediction System**:
   - Interactive single car prediction
   - Batch prediction capability
   - Handles unseen categories gracefully

## Feature Importance

The most important features for price prediction are:
1. **Present_Price**: Current market price
2. **Car_Age**: Age of the vehicle
3. **Driven_kms**: Kilometers driven
4. **Year**: Manufacturing year
5. **Brand**: Car brand

## Real-World Applications

This price prediction model can be used for:
- **Car Dealerships**: Estimate fair selling prices
- **Buyers**: Determine reasonable purchase prices
- **Insurance Companies**: Assess vehicle values
- **Financial Institutions**: Determine loan amounts
- **Online Marketplaces**: Provide price recommendations

## Technical Details

- **Language**: Python 3.x
- **Libraries**: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- **Model**: Random Forest Regressor
- **Data Split**: 80% training, 20% testing
- **Random State**: 42 (for reproducibility)

## Future Improvements

1. **Data Enhancement**:
   - Include more features (engine capacity, horsepower, etc.)
   - Add geographical location data
   - Incorporate market trends

2. **Model Enhancement**:
   - Try advanced algorithms (XGBoost, Neural Networks)
   - Implement hyperparameter tuning
   - Add cross-validation

3. **Deployment**:
   - Create a web interface
   - Develop a mobile app
   - Deploy as a REST API

## Contributing

Feel free to fork this repository and submit pull requests for improvements.

## License

This project is for educational purposes only.
