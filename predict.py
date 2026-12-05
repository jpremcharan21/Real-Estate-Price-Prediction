
import pickle
import pandas as pd

# Load saved model
with open("real_estate_model.pkl", "rb") as file:
    model = pickle.load(file)

print("REAL ESTATE PRICE PREDICTOR")

transaction_date = float(input("Enter transaction date: "))
house_age = float(input("Enter house age: "))
distance = float(input("Enter distance to nearest MRT station: "))
stores = int(input("Enter number of convenience stores: "))
latitude = float(input("Enter latitude: "))
longitude = float(input("Enter longitude: "))

new_house = pd.DataFrame([{
    "X1 transaction date": transaction_date,
    "X2 house age": house_age,
    "X3 distance to the nearest MRT station": distance,
    "X4 number of convenience stores": stores,
    "X5 latitude": latitude,
    "X6 longitude": longitude
}])

prediction = model.predict(new_house)

print("\nEstimated House Price:", round(prediction[0], 2))
