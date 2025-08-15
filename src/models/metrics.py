import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from typing import List
from src.utils.log import get_logger
from src.data.process_data import create_target_sequences

logger = get_logger()

def compute_mse_per_horizon(predictions: np.ndarray, y_test: np.ndarray, n_steps: int) -> List[float]:
    """
    Compute MSE per prediction horizon using pre-aligned target sequences.
    """
    target_sequences = create_target_sequences(y_test, n_steps)

    if predictions.shape != target_sequences.shape:
        raise ValueError(f"Shape mismatch: predictions {predictions.shape} vs targets {target_sequences.shape}")
    
    n_sequences, n_steps = predictions.shape
    mse_per_horizon = []
    
    for step in range(n_steps):
        # Extract predictions and targets for this horizon
        pred_step = predictions[:, step]
        true_step = target_sequences[:, step]
        
        # Remove any NaN values (if they exist)
        mask = ~(np.isnan(pred_step) | np.isnan(true_step))
        
        if np.sum(mask) == 0:
            mse_per_horizon.append(np.nan)
        else:
            mse = mean_squared_error(true_step[mask], pred_step[mask])
            mse_per_horizon.append(mse)
    
    return mse_per_horizon


def compute_feature_importances(model, features_cols: list[str], model_type: str) -> pd.DataFrame:
    feature_importances = pd.DataFrame(index=features_cols)
    if model_type == "rf":
        for step, estimator in enumerate(model.estimators_):
            if hasattr(estimator, "feature_importances_"):
                feature_importances[f"t+{step+1}"] = estimator.feature_importances_

    elif model_type == "lr" or model_type == "ridge" or model_type == "lasso" or model_type == "elasticnet":
        coefs = np.abs(model.coef_)
        if coefs.ndim > 1:
            coefs = np.mean(coefs, axis=0)
        feature_importances["t+1"] = coefs

    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return feature_importances