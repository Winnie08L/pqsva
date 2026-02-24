from typing import Optional, Callable, Tuple, List, Any
import numpy as np
import networkx as nx

#define custom typing for constraints
ConstraintFunction = Callable[[np.ndarray], bool] #takes a spin config (np.ndarray) and returns True if satisfied
ConstraintTuple = Tuple[ConstraintFunction, str] #with human readable description of the constraints

class Configuration:
    """
    A configuration class for configurations of different problem instances. 

    Attributes:
        n_spins (int): Number of spins in the system.
        edge_probability (float): probability of an edge existing in a random graph.
        node_weight (float): weight of a node in a graph. (h_i)
        edge_weight (float): weight of an edge in a graph (J_ij)
        A (float): Constraint coefficient for the problem Hamiltonian (if applicable).
        A_prime (float): Constraint coefficient for the post-processing Hamiltonian (A').
    """
    def __init__(self,
                 n_spins: int,
                 edge_probability: float,
                 node_weight: Optional[float] = 1.0,
                 edge_weight: Optional[float] = 1.0, 
                 constraints: Optional[List[ConstraintTuple]] = None,
                 A: float = 1.0,
                 A_prime: float = 10.0):
        self.n_spins = n_spins
        self.edge_probability = edge_probability
        self.node_weight = node_weight
        self.edge_weight = edge_weight
        self.constraints = constraints if constraints is not None else []
        self.A = A
        self.A_prime = A_prime
        #generate underlying graph
        self.graph = self._generate_graph()
    
    def _generate_graph(self) -> nx.Graph:
        """Generate underlying graph"""
        G = nx.erdos_renyi_graph(n = self.n_spins, p = self.edge_probability)
        for i in G.nodes():
            G.nodes[i]["weight"] = self.node_weight # Fixed: use G.nodes[i] syntax
        for (u, v) in G.edges():
            G[u][v]["weight"] = self.edge_weight # Fixed: consistent key name
        return G
    
    def check_all_constraints(self, solution: np.ndarray) -> Tuple[bool, List[str]]:
        """
        Check if a given solution satisfies all constraints.
        
        Args:
            solution (np.ndarray): An array representing the spin configuration (eg. +1, -1)
        
        Returns:
            Tuple[bool, List[str]]: 
                A tuple containing:
                    -True if all constriants satisfied, False otherwise.
                    -A list of description for violated constraints.
        """
        violated_description = []
        for check_func, description in self.constraints:
            if not check_func(solution):
                violated_description.append(description)
        
        all_satisfied = len(violated_description) == 0
        return all_satisfied, violated_description
    
    def get_graph(self) -> nx.Graph:
        return self.graph
    