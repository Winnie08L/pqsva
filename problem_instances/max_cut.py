import numpy as np
import networkx as nx
from typing import List, Tuple
from config import Configuration, ConstraintTuple

def generate_instance(n_nodes: int, edge_probability: float, A: float = 1.0, A_prime: float = 10.0) -> Configuration:
    """
    Generates a MaxCut problem instance.
    
    MaxCut on a graph G=(V,E) seeks to partition V into V1, V2 to maximize edges between them.
    This is equivalent to minimizing H = sum_{(i,j) in E} J_ij s_i s_j (antiferromagnetic).
    However, often MaxCut is formulated as MAXIMIZING cut size.
    In Ising formulation for minimization: H = sum_{(i,j) in E} sigma_i sigma_j.
    If sigma_i != sigma_j (cut), term is -1. If sigma_i == sigma_j (uncut), term is +1.
    So minimizing H maximizes cut.

    For GPP (Graph Partitioning), we usually have a constraint sum s_i = 0 (balanced partition).
    MaxCut usually implies NO constraints on partition size, but the user's pVSQA context 
    emphasizes *constrained* problems (like GPP). 
    
    If this is pure MaxCut, there are no constraints. 
    If this is Graph Partitioning (GPP) as per paper, we need the balanced constraint.
    The paper mentions GPP Explicitly. I will implement GPP here (MaxCut with balance constraint).
    """
    
    # Paper uses GPP as example: "divides node set ... into two subsets with equal size"
    # Constraint: sum x_i = |V|/2  (if x_i in {0,1})
    # OR sum sigma_i = 0 (if sigma_i in {-1, 1})
    
    def balance_constraint(solution: np.ndarray) -> bool:
        # solution is +/- 1
        return abs(np.sum(solution)) <= 1e-1 # sum should be 0 for even N
        
    constraints: List[ConstraintTuple] = [
        (balance_constraint, "Balanced Partition: sum(sigma_i) == 0")
    ]
    
    # Note: For GPP, we want to Minimize Cut count. 
    # Actually GPP minimizes cut size while keeping partitions balanced.
    
    config = Configuration(
        n_spins=n_nodes,
        edge_probability=edge_probability,
        node_weight=0.0, # usually 0 for standard GPP
        edge_weight=1.0, # standard weight
        constraints=constraints,
        A=A,
        A_prime=A_prime
    )
    
    return config
