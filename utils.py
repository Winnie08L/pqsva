#for building basic functions 
from typing import List, Any, Callable, Dict, Tuple
import numpy as np
from qutip import Qobj, tensor, qeye, sigmaz, sigmax, basis
from config import Configuration
# import post_processing_logic inside the function to avoid circular import if needed, 
# or assume it's available. 
# actually better to inject the post-processor function as an argument to decouple.

ket0 = basis(2,0)
ket1 = basis(2,1)


def get_obj_hamiltonian(config: Configuration) -> Qobj:
    """
    Construct the objective function from the problem defined in Configuration.
    H_obj = sum_{(i,j) in E} J_{ij} sigma^z_i sigma^z_j
    
    Args:
        config (Configuration): The problem configuration containing the graph.

    Returns: 
        Qobj: The objective Hamiltonian (2^n x 2^n matrix)
    """
    graph = config.graph
    n_spins = config.n_spins

    if n_spins == 0:
        return qeye(1) * 0
    
    # We want to minimize H_obj.
    # For MaxCut/GPP: we want to minimize edges between SAME spins? 
    # No, MaxCut maximizes edges between DIFFERENT spins.
    # Sigma_i * Sigma_j = +1 (same), -1 (diff).
    # Minimizing (+1 * J) favors different spins.
    # So H = sum J_ij * sigma_z_i * sigma_z_j is correct for MaxCut.
    
    dims = [2] * n_spins
    H_obj = 0
    
    # Pre-compute identity list for efficiency? Qutip handles tensor well.
    # But building large sums can be slow. 
    # Use list of terms and sum at the end?
    
    for (u, v) in graph.edges():
        weight = graph[u][v].get("weight", 1.0)
        # operator list
        ops = [qeye(2) for _ in range(n_spins)]
        ops[u] = sigmaz()
        ops[v] = sigmaz()
        H_obj += weight * tensor(ops)

    return H_obj

def get_constraint_hamiltonian(config: Configuration) -> Qobj:
    """
    Construct the constraint Hamiltonian.
    For GPP: H_cst = A * (sum sigma_z_i - C)^2
    Usually C=0 for balanced partition of even nodes.
    
    H_cst = A * ( (sum sigma_i)^2 - 2C sum sigma_i + C^2 )
          = A * ( sum_i sigma_i^2 + sum_{i!=j} sigma_i sigma_j - ... )
          sigma_i^2 = I.
    
    We will strictly follow the paper's Def for GPP/QKP if possible.
    But here we implement a generic "Balanced" constraint penalty if present.
    In config.py we have 'A'.
    """
    graph = config.graph
    n_spins = config.n_spins
    
    if n_spins == 0:
        return qeye(1) * 0
        
    H_cst = 0
    
    # Check if we have a balanced constraint
    # We will assume if constraints list is not empty, we apply the 
    # standard GPP penalty: H = A * (sum sigma_z)^2
    # This is slightly ad-hoc but fits the GPP example.
    
    if config.constraints:
        # Construct operator S_z = sum_i sigma_z_i
        S_z = 0
        for i in range(n_spins):
            ops = [qeye(2) for _ in range(n_spins)]
            ops[i] = sigmaz()
            S_z += tensor(ops)
        
        # H_cst = A * S_z^2
        H_cst = config.A * (S_z * S_z)
        
    return H_cst

def get_fluctuation_hamiltonian(config: Configuration) -> Qobj:
    """
    H_q = - sum sigma_x_i
    (Minus sign typically used for transverse field in annealing to start ground state |-...->)
    """
    n_spins = config.n_spins
    if n_spins == 0:
        return qeye(1) * 0
        
    H_q = 0
    for i in range(n_spins):
        ops = [qeye(2) for _ in range(n_spins)]
        ops[i] = sigmax()
        H_q -= tensor(ops) # Minus sign is standard convention
        
    return H_q


def get_configuration_distribution(state_psi: Qobj, n_spins: int) -> Dict[str, float]:
    """
    Calculates P(sigma) = |<sigma|psi>|^2
    """
    if state_psi.type == "oper":
        # Density matrix
        probs = np.real(state_psi.diag())
    elif state_psi.type == "ket":
        # State vector
        probs = np.abs(state_psi.full().flatten())**2
    else:
        raise ValueError("Unknown state type")
        
    dist = {}
    for idx, p in enumerate(probs):
        if p > 1e-9: # Filter negligible
            bitstring = format(idx, f"0{n_spins}b")
            dist[bitstring] = p
            
    # Normalize (just in case)
    total = sum(dist.values())
    if total > 0:
        for k in dist:
            dist[k] /= total
            
    return dist

def calculate_cost(bitstring: str, H_obj: Qobj) -> float:
    """
    Calculate cost C(sigma) = <sigma|H_obj|sigma>
    Since sigma is a basis state, this is just the diagonal element corresponding to sigma.
    """
    # Convert bitstring to index
    idx = int(bitstring, 2)
    
    # Get diagonal element [idx]
    # Qutip Qobj.diag() returns the diagonal as a numpy array
    val = H_obj.diag()[idx]
    
    return np.real(val)

def get_renormalised_distribution(
        raw_prob_dist: Dict[str, float],
        post_processor: Callable[[str], str],
        objective_hamiltonian: Qobj,
        r: float = 100.0
) -> Dict[str, float]:
    """
    Eq. 7 in paper.
    1. Map all sigma' (from raw_prob_dist) to sigma (feasible) via post_processor.
    2. Aggregate probabilities: p_agg(sigma) = sum_{sigma': P(sigma')=sigma} p'(sigma').
    3. Sort sigma by Cost C(sigma).
    4. Keep top r%.
    5. Normalize.
    
    Args:
        raw_prob_dist: {bitstring: prob}
        post_processor: function taking bitstring -> bitstring (feasible)
        objective_hamiltonian: H_obj
        r: percentage to keep (0 < r <= 100)
    """
    
    # 1 & 2. Aggregate
    agg_dist: Dict[str, float] = {}
    
    for sigma_prime, prob in raw_prob_dist.items():
        sigma_feasible = post_processor(sigma_prime)
        agg_dist[sigma_feasible] = agg_dist.get(sigma_feasible, 0.0) + prob
        
    # 3. Sort by Cost
    # We need C(sigma) for each sigma in agg_dist
    # Note: H_obj is Qutip object.
    # We need to be careful about indexing.
    # We can pre-calculate diagonal of H_obj if it's not too large.
    H_diag = objective_hamiltonian.diag()
    
    def get_cost(bitstring):
        idx = int(bitstring, 2)
        return np.real(H_diag[idx])
    
    sorted_items = sorted(agg_dist.items(), key=lambda item: get_cost(item[0]))
    
    # 4. Filter top r%
    # "r% of solutions" - does it mean r% of the *unique found solutions* or top r% of probability mass?
    # Paper says: "using the top r% of solutions in terms of the cost function". 
    # Typically this means the top r-th percentile of the unique solutions found.
    # Let's assume r% of the *count* of unique solutions.
    
    n_unique = len(sorted_items)
    cutoff_index = int(np.ceil(n_unique * r / 100.0))
    cutoff_index = max(1, cutoff_index) # Keep at least 1
    
    kept_items = sorted_items[:cutoff_index]
    
    # 5. Normalize
    renormalised_dist = {}
    total_prob = sum(prob for _, prob in kept_items)
    
    if total_prob == 0:
        return {}
        
    for sigma, prob in kept_items:
        renormalised_dist[sigma] = prob / total_prob
        
    return renormalised_dist

def get_classical_ising_parameters(
    config: Configuration,
    A_prime: float = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts the classical Ising parameters (J, h) for the problem.
    H = sum_{i,j} J_{ij} s_i s_j + sum_i h_i s_i
    
    If A_prime is provided, it calculates parameters for Q' = H_obj + A' * H_cst_raw.
    Otherwise, it calculates parameters for H_Ising = H_obj + A * H_cst_raw.
    
    H_cst_raw (for GPP) is (sum s_i)^2 = sum_i s_i^2 + sum_{i!=j} s_i s_j = N + sum_{i!=j} s_i s_j.
    Constant shift N is ignored for optimization.
    So H_cst contributions: J_{ij} += A (for all i!=j), h_i += 0.
    
    Args:
        config: Problem configuration
        A_prime: Optional override for constraint penalty A.
        
    Returns:
        J: Interaction matrix (N x N)
        h: On-site fields (N)
    """
    n_spins = config.n_spins
    graph = config.graph
    
    J = np.zeros((n_spins, n_spins))
    h = np.zeros(n_spins)
    
    # 1. H_obj contributions
    # H_obj = sum_{(u,v) in E} w_{uv} s_u s_v
    # Since sum_{i,j} includes both (u,v) and (v,u), and s_u s_v = s_v s_u,
    # usually J matrix is symmetric and E = s.T @ J @ s (if 0.5 factor somewhere) 
    # OR E = sum_{i<j} J_{ij} s_i s_j.
    # My greedy_post_processing assumes E = s.T J s + h.T s (full matrix sum).
    # So if obj has term w * s_u * s_v, we should put w/2 in J[u,v] and w/2 in J[v,u].
    
    for (u, v) in graph.edges():
        weight = graph[u][v].get("weight", 1.0)
        J[u, v] += weight / 2.0
        J[v, u] += weight / 2.0
        
    # 2. H_cst contributions
    if config.constraints:
        penalty = A_prime if A_prime is not None else config.A
        # H_cst_raw = (sum s_i)^2 = sum_{i,j} s_i s_j
        #           = sum_i s_i^2 + sum_{i!=j} s_i s_j
        # s_i^2 = 1. Constant N ignored.
        # Term sum_{i!=j} s_i s_j. 
        # For each pair i!=j, coeff is 1.
        # So we add penalty/2 to J[i,j] and J[j,i].
        # In fact, (sum s_i)^2 = sum_i s_i * sum_j s_j = sum_{ij} s_i s_j.
        # J_cst[i,j] = 1 for all i,j.
        # J_cst[i,i] = 1 (constant term).
        
        # We add penalty/2 to every element J[i,j]
        # But my GPP logic: E = s.T J s + h.T s.
        # s.T J_cst s = sum_{ij} J_cst[ij] s_i s_j = sum_{ij} 1 s_i s_j = (sum s_i)^2.
        # So we just add penalty/2 to ALL J[i,j]? Or penalty?
        # If J[i,j] includes factor 1/2 from E definition.
        # If E = s.T J s, then J[i,j] = coeff/2 usually? No.
        # If E = sum J_{ij} s_i s_j.
        # Then J_{ij} = coeff. 
        # My logical E = s.T J s = sum_{i,j} J_{ij} s_i s_j.
        # So J_{ij} should be the coefficient itself?
        # Yes.
        # So for (sum s_i)^2 = sum_{i,j} 1 * s_i s_j.
        # The coefficient is 1.
        # So we add (A * 1) to J[i,j].
        
        # Wait, for H_obj: sum J_{uv} s_u s_v. 
        # Matrix form: J[u,v] s_u s_v + J[v,u] s_v s_u.
        # If J[u,v] = J[v,u] = w/2.
        # Then (w/2) s_u s_v + (w/2) s_v s_u = w s_u s_v. Correct.
        
        # So for H_cst = A * sum_{i,j} s_i s_j.
        # We need sum_{i,j} J[i,j] s_i s_j = A sum_{i,j} s_i s_j.
        # So J[i,j] += A.
        # Wait, previous logic was "penalty/2"?
        # Ah, if we iterate i < j. 
        
        J += penalty
                
    return J, h
