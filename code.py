import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
data = {
    "Area": [800, 1200, 1500, 2000, 2500, 3000, 3500, 4000, 5000],
    "Bedrooms": [2, 2, 3, 3, 4, 4, 5, 5, 6],
    "Age": [15, 10, 8, 5, 12, 7, 3, 2, 1],
    "CityTier": [3, 2, 2, 1, 2, 1, 1, 1, 1],   
    "Price": [25, 45, 60, 85, 90, 120, 150, 180, 220]  
}
df = pd.DataFrame(data)
X = df[["Area", "Bedrooms", "Age", "CityTier"]]
y = df["Price"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
print("\nEnter the details of the house:")
area = float(input("Area (in sq.ft): "))
bedrooms = int(input("Number of Bedrooms: "))
age = int(input("Age of House (years): "))
city_tier = int(input("City Tier (1=Metro, 2=Big City, 3=Small City): "))
user_input = pd.DataFrame([[area, bedrooms, age, city_tier]])
predicted_price = model.predict(user_input)[0]
print(f"\n🏡 Predicted House Price: ₹{predicted_price:.2f} Lakhs")