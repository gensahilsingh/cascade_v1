import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

class ExtendedSEIRModel:
    """
    19-parameter extended SEIR-based compartmental differential equation model.
    Compartments:
    S: Susceptible
    E: Exposed
    A: Asymptomatic
    P: Presymptomatic
    I_M: Infected (Mild)
    I_S: Infected (Severe)
    I_C: Infected (Critical)
    R: Recovered
    D: Deceased
    """

    def __init__(self, params):
        """
        params: dict of 19 epidemiological parameters
        1. beta_0: Base transmission rate
        2. sigma: Exposed to infectious rate (1 / incubation period)
        3. alpha: Fraction of cases that are strictly asymptomatic
        4. rho: Rate from presymptomatic to symptomatic (1 / presymptomatic period)
        5. p_m: Fraction of symptomatic that are mild
        6. p_s: Fraction of symptomatic that are severe
        7. p_c: Fraction of symptomatic that are critical
        8. gamma_a: Recovery rate for asymptomatic
        9. gamma_m: Recovery rate for mild
        10. gamma_s: Recovery rate for severe
        11. gamma_c: Recovery rate for critical survivors
        12. mu_c: Mortality rate for critical cases
        13. eta: Rate of severe deteriorating to critical if not recovering
        14. v_waning: Immunity waning rate (Recovered -> Susceptible)
        15. theta_adherence: Intervention adherence factor (0 to 1)
        16. kappa_mobility: Node-to-node mobility scale factor
        17. iso_factor: Isolation factor reducing transmission from symptomatic
        18. r_0_prior: Basic reproduction number prior
        19. transmission_heterogeneity: Contact network overdispersion (k)
        """
        self.params = params

    def get_effective_beta(self, t):
        beta_0 = self.params['beta_0']
        theta = self.params['theta_adherence']
        # Simple intervention step function example for sudden lockdown
        if t > 30.0:  # Lockdown kicks in at day 30
            return beta_0 * (1.0 - theta)
        return beta_0

    def system_derivatives(self, t, y, N):
        """
        ODE System Definition
        y = [S, E, A, P, I_M, I_S, I_C, R, D]
        """
        S, E, A, P, I_M, I_S, I_C, R, D = y
        
        # Unpack parameters
        beta = self.get_effective_beta(t)
        sigma = self.params['sigma']
        alpha = self.params['alpha']
        rho = self.params['rho']
        p_m = self.params['p_m']
        p_s = self.params['p_s']
        p_c = self.params['p_c']
        gamma_a = self.params['gamma_a']
        gamma_m = self.params['gamma_m']
        gamma_s = self.params['gamma_s']
        gamma_c = self.params['gamma_c']
        mu_c = self.params['mu_c']
        eta = self.params['eta']
        v_waning = self.params['v_waning']
        iso_factor = self.params['iso_factor']

        # Force of infection
        # Asymptomatic and Presymptomatic transmit at full beta
        # Symptomatic transmit at reduced rate due to isolation
        lambda_t = beta * (A + P + iso_factor * (I_M + I_S + I_C)) / N

        dS = -lambda_t * S + v_waning * R
        dE = lambda_t * S - sigma * E
        dA = sigma * alpha * E - gamma_a * A
        dP = sigma * (1 - alpha) * E - rho * P
        
        # Symptomatic branches
        new_symp = rho * P
        dI_M = new_symp * p_m - gamma_m * I_M
        dI_S = new_symp * p_s - gamma_s * I_S - eta * I_S
        dI_C = new_symp * p_c + eta * I_S - gamma_c * I_C - mu_c * I_C
        
        dR = gamma_a * A + gamma_m * I_M + gamma_s * I_S + gamma_c * I_C - v_waning * R
        dD = mu_c * I_C

        return [dS, dE, dA, dP, dI_M, dI_S, dI_C, dR, dD]

    def solve(self, y0, t_span, t_eval, N):
        sol = solve_ivp(
            fun=self.system_derivatives,
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            args=(N,),
            method='Radau'  # Stiff solver for sudden lockdown discontinuities
        )
        return sol

    def calculate_acceleration(self, y_values, t_values, N):
        """
        Calculates d^2I/dt^2 mathematically.
        I_total = A + P + I_M + I_S + I_C
        dI/dt = dE/dt(entering P and A) - recoveries - deaths + S becoming infected
        dI_total/dt = sigma * E - gamma_a * A - gamma_m * I_M - (gamma_s + eta) * I_S + eta*I_S - gamma_c*I_C - mu_c*I_C
                    = sigma * E - gamma_a * A - gamma_m * I_M - gamma_s * I_S - (gamma_c + mu_c) * I_C
        
        We differentiate dI_total/dt to get the acceleration.
        d²I/dt² = sigma * dE/dt - gamma_a * dA/dt - gamma_m * dI_M/dt - gamma_s * dI_S/dt - (gamma_c + mu_c) * dI_C/dt
        
        Handling L'Hôpital's Edge Cases:
        When evaluating the relative growth rate (1/I * dI/dt) at t->0, if I(0)=0 and dI/dt(0)=0,
        lim_{t->0} (dI/dt) / I = lim_{t->0} (d^2I/dt^2) / (dI/dt).
        """
        accelerations = []
        limits = []
        
        for i, t in enumerate(t_values):
            S, E, A, P, I_M, I_S, I_C, R, D = y_values[:, i]
            
            # Fetch 1st derivatives at this point
            derivatives = self.system_derivatives(t, y_values[:, i], N)
            dS, dE, dA, dP, dI_M, dI_S, dI_C, dR, dD = derivatives
            
            sigma = self.params['sigma']
            gamma_a = self.params['gamma_a']
            gamma_m = self.params['gamma_m']
            gamma_s = self.params['gamma_s']
            gamma_c = self.params['gamma_c']
            mu_c = self.params['mu_c']
            
            # Acceleration of total active infections
            d2I_dt2 = (sigma * dE - 
                       gamma_a * dA - 
                       gamma_m * dI_M - 
                       gamma_s * dI_S - 
                       (gamma_c + mu_c) * dI_C)
            accelerations.append(d2I_dt2)
            
            # Total active infections
            I_total = A + P + I_M + I_S + I_C
            dI_total_dt = (sigma * E - gamma_a * A - gamma_m * I_M - gamma_s * I_S - (gamma_c + mu_c) * I_C)
            
            # L'Hôpital's Rule limit evaluation
            if I_total < 1e-9 and abs(dI_total_dt) < 1e-9:
                if abs(dI_total_dt) < 1e-15:
                    limit_evaluation = 0.0 # Strict bound
                else:
                    limit_evaluation = d2I_dt2 / dI_total_dt
            else:
                limit_evaluation = dI_total_dt / max(I_total, 1e-9)
                
            limits.append(limit_evaluation)
            
        return np.array(accelerations), np.array(limits)
