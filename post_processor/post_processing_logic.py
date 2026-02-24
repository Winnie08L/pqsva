from typing import List, Tuple, Set
import numpy as np
from qutip import Qobj
from config import Configuration

def greedy_post_processing(
        sigma_prime: str,
        J: np.ndarray,
        h: np.ndarray, 
        n_spins: int
) -> str:
    """
    Algorithm 1: Greedy Postprocessing Algorithm.
    
    Refines a binary string sigma' to sigma by iteratively flipping spins 
    that reduce the energy of H = sum_{i,j} J_ij s_i s_j + sum_i h_i s_i.
    
    Args:
        sigma_prime: input bitstring (e.g., "10101")
        J: Interaction matrix (N x N)
        h: On-site fields (N)
        n_spins: number of spins
        
    Returns:
        sigma: refined bitstring
    """
    
    # Map '0' -> +1, '1' -> -1
    spins = np.array([1 if c == '0' else -1 for c in sigma_prime], dtype=float)
    
    # Energy E = s.T @ J @ s + h.T @ s
    # Since J is symmetric and we sum overall pairs (usually sum_{i<j}), 
    # but here let's assume J is the full matrix where diff_ij is counted once?
    # Or J_ij and J_ji both exist?
    # Standard Ising: H = sum_{i<j} J_{ij} s_i s_j + ...
    # If J is full symmetric matrix with zeros on diagonal: 
    # E = 0.5 * s.T @ J @ s + h.T @ s
    
    # Let's assume J is the full symmetric matrix.
    
    f = True
    while f:
        # Calculate Delta E for each flip
        # If we flip k (s_k -> -s_k):
        # Delta E = E_new - E_old
        # Change in linear term: h_k (-s_k) - h_k (s_k) = -2 h_k s_k
        # Change in quad term: 
        #   Terms involving k are sum_{j} J_{kj} s_k s_j 
        #   Since J symmetric: sum_{j} J_{kj} s_k s_j + sum_{i} J_{ik} s_i s_k = 2 sum_{j} J_{kj} s_k s_j
        #   Change is -2 * (2 * sum_{j!=k} J_{kj} s_k s_j) ??
        #   Wait.
        #   E = 0.5 sum sum J_ij s_i s_j.
        #   Part with k: 0.5 ( sum_j J_kj s_k s_j + sum_i J_ik s_i s_k )
        #               = sum_j J_kj s_k s_j
        #   Change (s_k -> -s_k): - (sum_j J_kj s_k s_j) - (original) = -2 sum_j J_kj s_k s_j
        
        # So Delta E_k = -2 s_k ( sum_j J_{kj} s_j + h_k )
        
        # Vectorized calculation:
        # effective_local_field[k] = (J @ s)[k] + h[k]
        # Delta E[k] = -2 * s[k] * effective_local_field[k]
        # BUT we assume J diagonal is 0.
        
        effective_field = J @ spins + h
        delta_E = -2 * spins * effective_field
        
        # Find best flip
        best_idx = np.argmin(delta_E)
        min_delta = delta_E[best_idx]
        
        if min_delta < -1e-9:
            # Flip
            spins[best_idx] *= -1
            # Optimization: can update effective_field incrementally? 
            # new_field = old_field + J[:, k] * (change_in_sk)
            # change_in_sk = -2 * old_sk
            # But N is small here.
        else:
            f = False
            
    # Convert back
    res_str = "".join(['0' if s > 0 else '1' for s in spins])
    return res_str

