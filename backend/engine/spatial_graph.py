import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from .ode_models import ExtendedSEIRModel

class SpatialGraphPandemic:
    """
    Simulates node-to-node transmission in a spatial graph network.
    Each node represents a population center (city).
    Edges represent mobility corridors.
    """

    def __init__(self, num_nodes=10000, infection_spread_radius=0.05):
        self.num_nodes = num_nodes
        # Generate random geospatial coordinates for nodes (lat, lon normalized)
        self.node_positions = np.random.rand(num_nodes, 2)
        
        # Population per node, following a power-law distribution
        self.populations = np.random.zipf(1.5, num_nodes) * 10000
        self.populations = np.clip(self.populations, 1000, 10_000_000)

        # Generate geometric graph based on proximity for mobility
        # Using KDTree internally in NetworkX to handle large N efficiently
        # Here we approximate a mobility matrix
        from scipy.spatial import cKDTree
        tree = cKDTree(self.node_positions)
        pairs = tree.query_pairs(infection_spread_radius)
        
        rows = []
        cols = []
        data = []
        for (i, j) in pairs:
            # Mobility is proportional to gravity model: Pop1 * Pop2 / d^2
            dist = np.linalg.norm(self.node_positions[i] - self.node_positions[j]) + 1e-5
            flux = (self.populations[i] * self.populations[j]) / (dist ** 2)
            # Normalize flux to an arbitrary scale
            flux = flux * 1e-12
            
            rows.extend([i, j])
            cols.extend([j, i])
            data.extend([flux, flux])
            
        # Adjacency/Mobility Matrix
        self.mobility_matrix = csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))
        
        # Store state for each node: [S, E, A, P, I_M, I_S, I_C, R, D] 
        self.state = np.zeros((num_nodes, 9), dtype=np.float64)
        self.state[:, 0] = self.populations  # S

    def seed_infection(self, node_index, cases):
        """Seed initial infected population at a specific node"""
        if self.state[node_index, 0] >= cases:
            self.state[node_index, 0] -= cases
            self.state[node_index, 4] += cases # Seed as I_M

    def step(self, dt, global_params):
        """
        Advance simulation by dt days.
        Combines intra-node ODE dynamics with inter-node mobility.
        """
        model = ExtendedSEIRModel(global_params)
        
        # 1. Transport dynamics (Movement between nodes)
        # People move from node i to node j. 
        # Focus on movement of Exposed and Asymptomatic individuals (they travel).
        # We compute flux vector: flux = Mobility_Matrix @ Population_State
        
        # E_travelers = self.mobility_matrix.dot(self.state[:, 1])
        # A_travelers = self.mobility_matrix.dot(self.state[:, 2])
        # P_travelers = self.mobility_matrix.dot(self.state[:, 3])
        
        # For simplicity, calculate net influx of active infections to each node
        # We'll use a simplified coupling: effective infected entering a node
        kappa = global_params.get('kappa_mobility', 0.01)
        
        # Sum of traveling infectious groups from neighboring nodes
        traveling_infectious = self.state[:, 2] + self.state[:, 3] + 0.1 * self.state[:, 4]
        
        influx_infectious = self.mobility_matrix.dot(traveling_infectious) * kappa
        
        # Add influx to Exposed compartment (representing new exposures driven by travelers)
        # In a fully coupled PDE/network ODE, they would literally move compartments.
        # But numerically, for 10k ODEs, we simulate inter-node coupling via lambda_t boost.
        
        for i in range(self.num_nodes):
            y0 = self.state[i, :]
            N = self.populations[i]
            
            # Boost local S -> E by cross-node infectious influx
            S = y0[0]
            beta = model.get_effective_beta(0)
            cross_infection_rate = beta * (influx_infectious[i] / N) * S * dt
            cross_infection_rate = min(cross_infection_rate, S)
            
            # Local update via ODE Step 
            # (Euler explicit for brevity here, replace with Radau if step size large)
            derivatives = model.system_derivatives(None, y0, N)
            
            # Update state
            for j in range(9):
                self.state[i, j] += derivatives[j] * dt
                
            # Apply cross node coupling separately
            self.state[i, 0] -= cross_infection_rate
            self.state[i, 1] += cross_infection_rate
            
            # Ensure no negative populations
            self.state[i, :] = np.clip(self.state[i, :], 0, None)

    def get_node_states(self):
        """Returns the current state dictionary for the 3D globe visualization"""
        return {
            "positions": self.node_positions.tolist(),
            "populations": self.populations.tolist(),
            "states": self.state.tolist() # [[S..D] for each node]
        }
