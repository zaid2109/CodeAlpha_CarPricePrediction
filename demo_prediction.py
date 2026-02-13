import pandas as pd
import numpy as np
import joblib

def predict_car_price(car_details):
    """
    Predict car price based on input details
    """
    
    # Load the saved model and preprocessing objects
    model = joblib.load('car_price_model.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    
    # Create a DataFrame from input
    current_year = 2024
    car_data = pd.DataFrame([car_details])
    
    # Feature engineering
    car_data['Car_Age'] = current_year - car_data['Year']
    car_data['Brand'] = car_data['Car_Name'].apply(lambda x: x.split()[0])
    
    # Drop unnecessary columns
    car_data = car_data.drop(['Car_Name'], axis=1)
    
    # Encode categorical variables
    categorical_columns = ['Fuel_Type', 'Selling_type', 'Transmission', 'Brand']
    
    for col in categorical_columns:
        if col in car_data.columns:
            # Handle unseen categories by assigning them to the most common class
            if car_data[col].iloc[0] not in label_encoders[col].classes_:
                car_data[col] = label_encoders[col].classes_[0]
            car_data[col] = label_encoders[col].transform(car_data[col])
    
    # Ensure columns are in the same order as training
    expected_columns = ['Year', 'Present_Price', 'Driven_kms', 'Fuel_Type', 
                       'Selling_type', 'Transmission', 'Owner', 'Car_Age', 'Brand']
    
    # Reorder columns
    car_data = car_data[expected_columns]
    
    # Make prediction
    prediction = model.predict(car_data)
    
    return prediction[0]

def demo_prediction():
    """
    Demonstrate prediction with sample data
    """
    
    print("Car Price Prediction Demo")
    print("=" * 40)
    
    # Sample car data for demonstration
    sample_cars = [
        {
            'Car_Name': 'Maruti Swift',
            'Year': 2015,
            'Present_Price': 6.5,
            'Driven_kms': 25000,
            'Fuel_Type': 'Petrol',
            'Selling_type': 'Dealer',
            'Transmission': 'Manual',
            'Owner': 0
        },
        {
            'Car_Name': 'Hyundai i20',
            'Year': 2017,
            'Present_Price': 8.2,
            'Driven_kms': 15000,
            'Fuel_Type': 'Diesel',
            'Selling_type': 'Dealer',
            'Transmission': 'Automatic',
            'Owner': 0
        },
        {
            'Car_Name': 'Honda City',
            'Year': 2016,
            'Present_Price': 10.5,
            'Driven_kms': 30000,
            'Fuel_Type': 'Petrol',
            'Selling_type': 'Individual',
            'Transmission': 'Manual',
            'Owner': 1
        }
    ]
    
    for i, car in enumerate(sample_cars, 1):
        print(f"\nCar {i}: {car['Car_Name']}")
        print(f"Year: {car['Year']}")
        print(f"Present Price: ₹{car['Present_Price']} lakh")
        print(f"Kilometers Driven: {car['Driven_kms']}")
        print(f"Fuel Type: {car['Fuel_Type']}")
        print(f"Seller: {car['Selling_type']}")
        print(f"Transmission: {car['Transmission']}")
        print(f"Previous Owners: {car['Owner']}")
        
        # Make prediction
        predicted_price = predict_car_price(car)
        
        print(f"\nPredicted Price = ₹{predicted_price:.1f} lakh")
        print("-" * 40)

if __name__ == "__main__":
    demo_prediction()
