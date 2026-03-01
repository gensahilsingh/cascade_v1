import pymc as pm
import numpy as np
import pytensor.tensor as pt
from .ode_models import ExtendedSEIRModel

class BayesianCalibration:
    """
    Bayesian Probabilistic Programming using PyMC.
    Estimates the posterior distribution of beta, R0, and other key
    epidemiological parameters given historical Ground Truth data using MCMC.
    """
    
    def __init__(self, ground_truth_data, population, prior_params):
        """
        ground_truth_data: array-like of daily new infected counts
        population: total population N
        prior_params: dictionary of parameter point estimates from Qwen 2.5
        """
        self.ground_truth = np.array(ground_truth_data)
        self.N = population
        self.prior_params = prior_params
        self.days = len(ground_truth_data)
        
    def build_model(self):
        with pm.Model() as self.model:
            # Priors
            # We use LogNormal for positive constraints on transmission
            beta_prior_mu = np.log(self.prior_params.get('beta_0', 0.3) + 1e-5)
            sigma_prior_mu = np.log(self.prior_params.get('sigma', 0.2) + 1e-5)
            
            beta = pm.LogNormal('beta', mu=beta_prior_mu, sigma=0.5)
            # R0 is derived or estimated. For simplicity, R0 ~ beta / recovery_rate
            # We explicitly track it. Let's sample recovery rate as well
            gamma_m = pm.TruncatedNormal('gamma_m', mu=self.prior_params.get('gamma_m', 0.1), sigma=0.05, lower=0.01)
            
            # R0 calculation (simplified deterministic based on beta and gamma)
            R0 = pm.Deterministic('R0', beta / gamma_m)
            
            # Initial conditions (can also be parameterized)
            I0 = pm.HalfNormal('I0', sigma=100)
            
            # SIR-like simplified forward pass within PyTensor for fast MCMC gradient evaluation
            # (Note: running the full 19-param SciPy ODE inside PyMC dynamically requires slow Custom Op or Sunode.
            # Here we demonstrate a flexible SIR core mapped to our data stream for demonstration of inference)
            
            def step(S_prev, I_prev, R_prev, beta, gamma_m, N):
                new_I = beta * S_prev * I_prev / N
                new_R = gamma_m * I_prev
                S_next = S_prev - new_I
                I_next = I_prev + new_I - new_R
                R_next = R_prev + new_R
                return S_next, I_next, R_next, new_I
            
            S0 = self.N - I0
            R0_comp = pt.as_tensor_variable(0.0)
            
            # Use PyTensor scan for dynamic time series evaluation
            outputs, updates = pm.pytensorf.scan(
                fn=step,
                outputs_info=[
                    {"initial": S0},
                    {"initial": I0},
                    {"initial": R0_comp},
                    None # new_I
                ],
                non_sequences=[beta, gamma_m, self.N],
                n_steps=self.days
            )
            
            S_t, I_t, R_t, new_I_t = outputs
            
            # Likelihood
            # Negative Binomial is ideal for overdispersed case counts
            alpha_dispersion = pm.Exponential('alpha_dispersion', 1.0)
            
            # ground_truth shape must match new_I_t shape
            pm.NegativeBinomial('obs',
                                mu=new_I_t + 1e-5, # Add epsilon to prevent mu=0 error
                                alpha=alpha_dispersion,
                                observed=self.ground_truth)
            
    def sample(self, draws=1000, tune=1000, chains=4):
        with self.model:
            # NUTS sampler
            self.trace = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=0.9, return_inferencedata=True)
            return self.trace
            
    def get_credible_intervals(self, var_name, hdi_prob=0.95):
        import arviz as az
        summary = az.summary(self.trace, hdi_prob=hdi_prob, var_names=[var_name])
        return summary
