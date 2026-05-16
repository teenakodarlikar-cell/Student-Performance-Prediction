import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

# 1. Dataset load
df = pd.read_csv("data/StudentsPerformance.csv")

# 2. Encode categorical columns
le = LabelEncoder()

df['gender'] = le.fit_transform(df['gender'])
df['race/ethnicity'] = le.fit_transform(df['race/ethnicity'])
df['parental level of education'] = le.fit_transform(df['parental level of education'])
df['lunch'] = le.fit_transform(df['lunch'])
df['test preparation course'] = le.fit_transform(df['test preparation course'])

# 3. Features and target
X = df.drop('math score', axis=1)
y = df['math score']

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Evaluate model
score = model.score(X_test, y_test)
print("Model Accuracy (R² Score):", score)
print("Percentage:", round(score * 100, 2), "%")

# 7. Save model
with open("student_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully as student_model.pkl")

# 8. Sample prediction
sample_data = [[
    0,   # gender (female)
    2,   # race/ethnicity
    3,   # parental education
    1,   # lunch
    0,   # test preparation course
    90,  # reading score
    95   # writing score
]]

predicted_score = model.predict(sample_data)
print("Predicted Math Score:", round(predicted_score[0], 2))