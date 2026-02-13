import pandas as pd
import numpy as np
import joblib

def predict_car_price(car_details):
    """
    Predict car price based on input details
    
    Parameters:
    car_details (dict): Dictionary containing car information
        - Year: Manufacturing year
        - Present_Price: Current market price
        - Driven_kms: Kilometers driven
        - Fuel_Type: 'Petrol', 'Diesel', or 'CNG'
        - Selling_type: 'Dealer' or 'Individual'
        - Transmission: 'Manual' or 'Automatic'
        - Owner: Number of previous owners (0, 1, 3)
        - Car_Name: Full car name (for brand extraction)
    
    Returns:
    float: Predicted selling price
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

def main():
    """
    Interactive function to get user input and predict car price
    """
    
    print("Car Price Prediction System")
    print("=" * 40)
    
    # Get user input
    try:
        car_name = input("Enter car name (e.g., 'Maruti Swift'): ")
        year = int(input("Enter manufacturing year (e.g., 2015): "))
        present_price = float(input("Enter present price (in lakhs): "))
        driven_kms = int(input("Enter kilometers driven: "))
        
        print("\nFuel Type Options: Petrol, Diesel, CNG")
        fuel_type = input("Enter fuel type: ").title()
        
        print("\nSelling Type Options: Dealer, Individual")
        selling_type = input("Enter selling type: ").title()
        
        print("\nTransmission Options: Manual, Automatic")
        transmission = input("Enter transmission type: ").title()
        
        print("\nOwner Options: 0, 1, 3")
        owner = int(input("Enter number of previous owners: "))
        
        # Create car details dictionary
        car_details = {
            'Car_Name': car_name,
            'Year': year,
            'Present_Price': present_price,
            'Driven_kms': driven_kms,
            'Fuel_Type': fuel_type,
            'Selling_type': selling_type,
            'Transmission': transmission,
            'Owner': owner
        }
        
        # Make prediction
        predicted_price = predict_car_price(car_details)
        
        print(f"\nPredicted Selling Price: ₹{predicted_price:.2f} lakhs")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Please check your input and try again.")

def batch_prediction():
    """
    Function to make predictions for multiple cars from a CSV file
    """
    
    print("Batch Car Price Prediction")
    print("=" * 30)
    
    # Load the saved model and preprocessing objects
    model = joblib.load('car_price_model.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    
    # Read the input CSV
    input_file = input("Enter input CSV file path: ")
    
    try:
        df = pd.read_csv(input_file)
        
        # Feature engineering
        current_year = 2024
        df['Car_Age'] = current_year - df['Year']
        df['Brand'] = df['Car_Name'].apply(lambda x: x.split()[0])
        
        # Drop unnecessary columns
        df_processed = df.drop(['Car_Name'], axis=1)
        
        # Encode categorical variables
        categorical_columns = ['Fuel_Type', 'Selling_type', 'Transmission', 'Brand']
        
        for col in categorical_columns:
            if col in df_processed.columns:
                # Handle unseen categories
                for idx, value in enumerate(df_processed[col]):
                    if value not in label_encoders[col].classes_:
                        df_processed.loc[idx, col] = label_encoders[col].classes_[0]
                df_processed[col] = label_encoders[col].transform(df_processed[col])
        
        # Ensure columns are in the same order as training
        expected_columns = ['Year', 'Present_Price', 'Driven_kms', 'Fuel_Type', 
                           'Selling_type', 'Transmission', 'Owner', 'Car_Age', 'Brand']
        
        df_processed = df_processed[expected_columns]
        
        # Make predictions
        predictions = model.predict(df_processed)
        
        # Add predictions to original dataframe
        df['Predicted_Price'] = predictions
        
        # Save results
        output_file = input_file.replace('.csv', '_predictions.csv')
        df.to_csv(output_file, index=False)
        
        print(f"Predictions saved to: {output_file}")
        print(f"Total predictions made: {len(predictions)}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    print("Choose prediction mode:")
    print("1. Single car prediction")
    print("2. Batch prediction from CSV")
    
    choice = input("Enter your choice (1 or 2): ")
    
    if choice == "1":
        main()
    elif choice == "2":
        batch_prediction()
    else:
        print("Invalid choice. Please run the program again.")
