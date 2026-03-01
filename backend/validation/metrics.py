import numpy as np
from scipy.stats import norm

class ValidationMetrics:
    """
    Computes rigorous statistical metrics for Q1 journal submissions.
    Evaluates simulated epidemiological trajectories against historical ground truth.
    """
    
    @staticmethod
    def calculate_rmse(y_true, y_pred_mean):
        """Root Mean Square Error"""
        return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred_mean)) ** 2))

    @staticmethod
    def calculate_mae(y_true, y_pred_mean):
        """Mean Absolute Error"""
        return np.mean(np.abs(np.array(y_true) - np.array(y_pred_mean)))

    @staticmethod
    def calculate_crps(y_true, posterior_samples):
        """
        Continuous Ranked Probability Score (CRPS).
        Calculated numerically across the Monte Carlo posterior samples for each time step.
        CRPS = E_F|X - Y| - 0.5 * E_F,F'|X - X'|
        where F is the forecast distribution (posterior samples), y is the observation.
        """
        y_true = np.array(y_true) # shape: (T,)
        S = np.array(posterior_samples) # shape: (num_samples, T)
        
        num_samples = S.shape[0]
        T = S.shape[1]
        
        crps_per_day = np.zeros(T)
        
        # We sort samples across the sample dimension for faster numerical logic limit
        S_sorted = np.sort(S, axis=0)
        
        for t in range(T):
            obs = y_true[t]
            samples = S_sorted[:, t]
            
            # Using the empirical CDF formulation of CRPS
            # CRPS(F, y) = 1/N sum_{i=1}^N |X_i - y| - 1/(2N^2) sum_{i=1}^N sum_{j=1}^N |X_i - X_j|
            # A more numerically stable linear time array expression:
            
            diff_to_obs = np.abs(samples - obs)
            term1 = np.mean(diff_to_obs)
            
            # For sorted samples X, the double sum |X_i - X_j| can be computed in O(N)
            w = 2 * np.arange(1, num_samples + 1) - num_samples - 1
            term2 = np.sum(w * samples) / (num_samples * num_samples)
            
            crps_per_day[t] = term1 - term2
            
        return crps_per_day, np.mean(crps_per_day)

    @staticmethod
    def check_credible_intervals(y_true, posterior_samples, interval=0.95):
        """
        Calculates the 95% Bayesian credible bounds and checks what percentage
        of Ground Truth data falls inside these bounds.
        Expectation for a well-calibrated model is roughly `interval` (95%).
        """
        lower_percentile = (1 - interval) / 2 * 100
        upper_percentile = (1 + interval) / 2 * 100
        
        lower_bound = np.percentile(posterior_samples, lower_percentile, axis=0)
        upper_bound = np.percentile(posterior_samples, upper_percentile, axis=0)
        
        within_bounds = (y_true >= lower_bound) & (y_true <= upper_bound)
        calibration_score = np.mean(within_bounds)
        
        return {
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "pct_inside_bounds": calibration_score
        }

    @staticmethod
    def generate_full_report(y_true, posterior_samples):
        y_pred_mean = np.mean(posterior_samples, axis=0)
        
        rmse = ValidationMetrics.calculate_rmse(y_true, y_pred_mean)
        mae = ValidationMetrics.calculate_mae(y_true, y_pred_mean)
        daily_crps, mean_crps = ValidationMetrics.calculate_crps(y_true, posterior_samples)
        calibration = ValidationMetrics.check_credible_intervals(y_true, posterior_samples)
        
        return {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "Mean_CRPS": float(mean_crps),
            "Coverage_95_pct": float(calibration["pct_inside_bounds"])
        }
