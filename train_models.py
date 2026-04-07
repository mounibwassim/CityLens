import os
import kagglehub
import pandas as pd
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
import xgboost as xgb
from sklearn.model_selection import train_test_split
import joblib
import warnings

warnings.filterwarnings('ignore')

def train_smart_mobility_model():
    print("Downloading Smart Mobility Traffic Dataset...")
    path = kagglehub.dataset_download("ziya07/smart-mobility-traffic-dataset")
    csv_path = os.path.join(path, "smart_mobility_dataset.csv")
    df = pd.read_csv(csv_path)

    # Preprocessing
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], utc=True, errors='coerce')
    df['Hour'] = df['Timestamp'].dt.hour
    df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
    df.drop(columns=['Timestamp', 'Month'], inplace=True, errors='ignore')
    
    # Dummies
    df = pd.get_dummies(df, columns=['Traffic_Light_State', 'Weather_Condition'])
    
    # Save the expected dummy columns to ensure app.py provides exactly these
    feature_columns = df.drop('Traffic_Condition', axis=1).columns.tolist()
    
    # Target
    custom_order = [['Low', 'Medium', 'High']]
    oe = OrdinalEncoder(categories=custom_order)
    y_encoded = oe.fit_transform(df[['Traffic_Condition']]).ravel()
    
    # Scaling
    scaler = StandardScaler()
    num_cols = [
        'Vehicle_Count', 'Traffic_Speed_kmh', 'Road_Occupancy_%', 'Sentiment_Score',
        'Ride_Sharing_Demand', 'Parking_Availability', 'Emission_Levels_g_km',
        'Energy_Consumption_L_h', 'Latitude', 'Longitude'
    ]
    df[num_cols] = scaler.fit_transform(df[num_cols])
    
    X = df.drop('Traffic_Condition', axis=1)
    y = y_encoded
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    os.makedirs('models', exist_ok=True)
    
    # Models to train
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, solver='lbfgs'),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
        'SVM': LinearSVC(max_iter=10000, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, max_depth=10, random_state=42, use_label_encoder=False, eval_metric='mlogloss')
    }
    
    for name, model in models.items():
        print(f"Training {name} (Dataset 2)...")
        model.fit(X_train, y_train)
        clean_name = name.lower().replace(" ", "_")
        joblib.dump(model, f'models/{clean_name}_ds2.joblib')

    # Save artifacts and test data
    joblib.dump(scaler, 'models/scaler_ds2.joblib')
    joblib.dump(oe, 'models/oe_ds2.joblib')
    joblib.dump(feature_columns, 'models/feature_columns_ds2.joblib')
    joblib.dump({'X_test': X_test, 'y_test': y_test}, 'models/test_data_ds2.joblib')
    joblib.dump(df, 'models/full_data_ds2.joblib') # for plotting
    
    print("Saved Dataset 2 Models and Preprocessors")

def train_traffic_prediction_model():
    print("Downloading Traffic Prediction Dataset...")
    path = kagglehub.dataset_download("hasibullahaman/traffic-prediction-dataset")
    csv_path = os.path.join(path, "TrafficTwoMonth.csv")
    df = pd.read_csv(csv_path)

    df['Day'] = df['Date'].astype(str).str.zfill(2)
    df['Datetime'] = pd.to_datetime('2023-01-' + df['Day'] + ' ' + df['Time'], errors='coerce')
    
    df['Hour'] = df['Datetime'].dt.hour
    df['Minute'] = df['Datetime'].dt.minute
    df['DayOfWeek'] = df['Datetime'].dt.dayofweek
    
    df.drop(columns=['Time', 'Date', 'Datetime', 'Day of the week', 'Day', 'Month'], inplace=True, errors='ignore')
    
    custom_order = [['low', 'normal', 'high', 'heavy']]
    oe = OrdinalEncoder(categories=custom_order)
    y_encoded = oe.fit_transform(df[['Traffic Situation']]).ravel()
    
    features_to_scale = ['CarCount', 'BikeCount', 'BusCount', 'TruckCount', 'Total']
    scaler = StandardScaler()
    df[features_to_scale] = scaler.fit_transform(df[features_to_scale])
    
    feature_columns = df.drop('Traffic Situation', axis=1).columns.tolist()

    X = df.drop(columns=['Traffic Situation'])
    y = y_encoded
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, solver='lbfgs'),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
        'SVM': LinearSVC(max_iter=10000, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, max_depth=10, random_state=42, use_label_encoder=False, eval_metric='mlogloss')
    }
    
    for name, model in models.items():
        print(f"Training {name} (Dataset 3)...")
        model.fit(X_train, y_train)
        clean_name = name.lower().replace(" ", "_")
        joblib.dump(model, f'models/{clean_name}_ds3.joblib')

    # Save artifacts and test data
    joblib.dump(scaler, 'models/scaler_ds3.joblib')
    joblib.dump(oe, 'models/oe_ds3.joblib')
    joblib.dump(feature_columns, 'models/feature_columns_ds3.joblib')
    joblib.dump({'X_test': X_test, 'y_test': y_test}, 'models/test_data_ds3.joblib')
    joblib.dump(df, 'models/full_data_ds3.joblib') # for plotting
    
    print("Saved Dataset 3 Models and Preprocessors")

if __name__ == "__main__":
    train_smart_mobility_model()
    train_traffic_prediction_model()
    print("All models trained and saved to models/ directory successfully!")
