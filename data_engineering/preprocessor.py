import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.decomposition import PCA

def preprocess_data(X, use_pca=False):
    # Define feature lists based on the columns in X after initial transformation
    # Assuming all columns except 'sasdate' are numeric and need imputation/scaling
    numeric_features = [col for col in X.columns if col != "sasdate"]
    
    # numeric features pipeline
    # Impute NaNs introduced by transformations like diff()
    numeric_transformer = Pipeline(steps = [
        ("imputer", SimpleImputer(strategy = "mean")), # Use mean, median, or other strategy. No NaNs should be left after ffill, but just in case we impute here.
        
        ("scaler", StandardScaler()) # Standardize features
    ])

    # Combine transformers using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers = [
            ("numeric", numeric_transformer, numeric_features),
        ],
        remainder = "drop", # Drop columns not specified (like 'sasdate' implicitly if not in drop_features list used elsewhere)
        verbose_feature_names_out=False # Keep original feature names
    )

    # Apply the preprocessor to the transformed data X
    # Note: X already had transform_series applied
    processed_array = preprocessor.fit_transform(X)

    # Create the final DataFrame
    processed_X = pd.DataFrame(
        processed_array,
        columns=preprocessor.get_feature_names_out(),
        index=X.index # Preserve the original index if needed (e.g., time series index)
    )
    
    if use_pca:
        # Step 2: Apply PCA to the processed data
        # Note: PCA is sensitive to scaling, so ensure data is standardized before applying PCA

        # Fit PCA on the processed data
        pca = PCA(n_components=0.95)  # Keep 95% of variance, adjust as needed
        pca_array = pca.fit_transform(processed_X)

        # Convert the PCA-transformed data into a DataFrame
        pca_df = pd.DataFrame(
            pca_array,
            columns=[f"PC_{i+1}" for i in range(pca_array.shape[1])],
            index=processed_X.index  # Preserve the original index
        )
        processed_X = pca_df.copy()

    return processed_X
