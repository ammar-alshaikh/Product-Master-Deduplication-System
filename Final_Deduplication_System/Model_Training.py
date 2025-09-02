# Model Training Code - How the AI Deduplication Model Was Trained

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_training_data():
    """Load the training data with 4,000 labeled product pairs"""
    print(" Loading training data...")
    
    # Load the training data (4,000 product pairs with 26 features + label)
    df = pd.read_csv("Training_Data.csv")
    
    print(f"    Loaded {len(df):,} training examples")
    print(f"    Features: {df.shape[1] - 3} (excluding product names and label)")
    
    # Show data distribution
    label_counts = df['label'].value_counts()
    print(f"    Duplicates: {label_counts[1]:,} ({label_counts[1]/len(df)*100:.1f}%)")
    print(f"    Non-duplicates: {label_counts[0]:,} ({label_counts[0]/len(df)*100:.1f}%)")
    
    return df

def prepare_features(df):
    """Prepare features for training"""
    print("\n Preparing features...")
    
    # Feature columns (exclude product names and label)
    feature_columns = [col for col in df.columns 
                      if col not in ['product_1_norm', 'product_2_norm', 'label']]
    
    print(f"    Feature columns: {len(feature_columns)}")
    
    # Extract features and target
    X = df[feature_columns].copy()
    y = df['label'].copy()
    
    # Handle any missing values
    X = X.fillna(0)
    
    print(f"    Feature matrix shape: {X.shape}")
    print(f"    Target shape: {y.shape}")
    
    return X, y, feature_columns

def train_lightgbm_model(X, y, feature_names):
    """Train the LightGBM model"""
    print("\n🤖 Training LightGBM Model...")
    
    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"    Training set: {len(X_train):,} examples")
    print(f"    Test set: {len(X_test):,} examples")
    
    # LightGBM parameters (optimized for duplicate detection)
    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.1,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42
    }
    
    # Create LightGBM datasets
    train_data = lgb.Dataset(X_train, label=y_train)
    valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
    # Train the model
    print("    Training in progress...")
    model = lgb.train(
        lgb_params,
        train_data,
        valid_sets=[valid_data],
        num_boost_round=1000,
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    
    # Evaluate on test set
    y_pred_proba = model.predict(X_test)
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"    Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Show feature importance
    print("\n Top 10 Most Important Features:")
    feature_importance = model.feature_importance(importance_type='gain')
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    for i, (_, row) in enumerate(importance_df.head(10).iterrows()):
        print(f"   {i+1:2d}. {row['feature']:<25} {row['importance']:>8.1f}")
    
    return model, accuracy, importance_df

def create_model_package(model, feature_names, scaler=None):
    """Create the model package for deployment"""
    print("\n📦 Creating model package...")
    
    # Create model package (same format as the existing trained model)
    model_package = {
        'model': model,
        'model_name': 'LightGBM',
        'feature_names': feature_names,
        'scaler': scaler,
        'use_scaled': scaler is not None,
        'training_info': {
            'model_type': 'LightGBM Gradient Boosting',
            'features_count': len(feature_names),
            'training_examples': 4002,
            'duplicates_ratio': 0.375  # 37.5% duplicates in training data
        }
    }
    
    return model_package

def main():
    """Main training pipeline"""
    print(" GULF CRAFT AI DEDUPLICATION MODEL TRAINING")
    print("=" * 60)
    
    # Step 1: Load training data
    df = load_training_data()
    
    # Step 2: Prepare features
    X, y, feature_names = prepare_features(df)
    
    # Step 3: Optional - Scale features (the current model doesn't use scaling)
    use_scaling = False  
    scaler = None
    
    if use_scaling:
        print("\n Scaling features...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=feature_names)
        print("   Features scaled")
    
    # Step 4: Train the model
    model, accuracy, importance_df = train_lightgbm_model(X, y, feature_names)
    
    # Step 5: Create model package
    model_package = create_model_package(model, feature_names, scaler)
    
    # Step 6: Save the trained model
    output_file = "Trained_Deduplication_Model_New.pkl"
    joblib.dump(model_package, output_file)
    
    print(f"\n Model saved to: {output_file}")
    print(f" Final Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(" Training completed successfully!")
    
    # Step 7: Show example predictions
    print("\n🔍 Example Predictions:")
    sample_indices = [0, 1, 2]
    for idx in sample_indices:
        features = X.iloc[idx:idx+1]
        prediction = model.predict(features)[0]
        actual = y.iloc[idx]
        
        print(f"   Example {idx+1}: Predicted={prediction:.3f}, Actual={actual}")

if __name__ == "__main__":
    main()