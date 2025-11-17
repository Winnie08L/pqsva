#for building basic functions 
from typing import List, Any, Callable
import numpy as np
from qutip import *
from config import Configuration

ket0 = basis(2,0)
ket1 = basis(2,1)


def get_obj_hamiltonian(config: Configuration) -> qutip.Qobj:
    """
    Construct the objective function from the problem defined in Configuration, 
    based on graph structure and potential constraints.

    From the paper, the objective Hamiltonian is in the form: 
    H_obj = \sum_{(i,j) in E} J_{ij} \sigma^z _i \sigma^z _j,
    here J_{ij} can be seen as the weight.

    Args:
        config (Configuration): The problem configuration containing the graph.

    Returns: 
        Qobj: The objective Hamiltonian as a QuTip QObj (a 2^n x 2^n matrix)
    """
    graph = config.config
    n_spins = config.n_spins

    if n_spins == 0:
        return qutip.qeye(1) * 0
    
    identity_ops = [qutip.qeye(2)]*n_spins
    H_obj = 0 * qutip.tensor(identity_ops)
    
    for (i, j, data) in graph.edges(data = True):
        J_ij = data.get("edge weight", 1.0) #get interaction, default to 1.0 if not present
        #create list of identity operators
        identity_ops_copy = identity_ops
        #should note that \sigma_i * \sigma_j is actually I*I*...*I_{i-1}*\sigma_i*\sigma_j*I*...*I
        identity_ops_copy[i], identity_ops_copy[j] = qutip.sigmaz()
        H_obj += J_ij * qutip.tensor(identity_ops_copy)

    return H_obj



def get_constraint_hamiltonian(config: Configuration) -> qutip.Qobj:
    """
    Construct the constraint function from the problem defined in Configuration, 
    based on graph structure and potential constraints.

    From the paper, the constriant Hamiltonian is in the form of an applied field on spins: 
    H_cst = \sum_{i in V} h_i \sigma^z _i + H_0, 
    ie. the original constriant is in the form: \sum_{i in V} h_i \sigma^z _i  = H_0

    Args:
        config (Configuration): The problem configuration containing the graph.

    Returns: 
        Qobj: The constriant Hamiltonian as a QuTip QObj (a 2^n x 2^n matrix)
    """
    graph = config.config
    n_spins = config.n_spins

    if n_spins == 0:
        return qutip.qeye(1) * 0
    
    identity_ops = [qutip.qeye(2)]*n_spins
    H_cst = 0 * qutip.tensor(identity_ops)
    
    for (i, data) in graph.nodes(data = True):
        h_i = data.get("node weight", 1.0) #get interaction, default to 1.0 if not present
        #create list of identity operators
        identity_ops_copy = identity_ops
        #should note that \sigma_i  is actually I*I*...*I_{i-1}*\sigma_i*I*...*I
        identity_ops_copy[i] = qutip.sigmaz()
        H_cst += h_i * qutip.tensor(identity_ops_copy)

    return H_cst

def get_fluctuation_hamiltonian(config: Configuration) -> qutip.Qobj:
    """
    Construct the constraint function from the problem defined in Configuration, 
    based on graph structure and potential constraints.

    From the paper, the fluctuation Hamiltonian is in the form of a transverse field on spins: 
    H_q = \sum_{i in V} \sigma^x _i

    Args:
        config (Configuration): The problem configuration containing the graph.

    Returns: 
        Qobj: The constriant Hamiltonian as a QuTip QObj (a 2^n x 2^n matrix)
    """
    graph = config.config
    n_spins = config.n_spins

    if n_spins == 0:
        return qutip.qeye(1) * 0
    
    identity_ops = [qutip.qeye(2)]*n_spins
    H_q = 0 * qutip.tensor(identity_ops)
    
    for (i, _) in graph.nodes(data = False):
        #create list of identity operators
        identity_ops_copy = identity_ops
        identity_ops_copy[i] = qutip.sigmax()
        H_q += qutip.tensor(identity_ops_copy)

    return H_q


def get_config_distribution(
        state_psi: qutip.Qobj,
        n_spins: int
) -> dict: 
    """
    Calculates the probability distribution P(σ) for all spin configurations σ
    from the final quantum state vector |ψ⟩.

    P(σ) = |⟨σ|ψ⟩|² = |ψ[σ]|² (where ψ[σ] is the amplitude for configuration σ)

    Args:
        state_psi (Qobj): The final quantum state vector |ψ⟩ obtained from the simulation,
                           represented as a QuTiP Qobj (a column vector).
        n_spins (int): The number of spins/qubits in the system.

    Returns:
        dict: A dictionary where keys are bitstring representations of spin configurations
              (e.g., '000', '001', ..., '111') and values are their corresponding probabilities P(σ).
              Only configurations with non-zero probability (above numerical precision) might be included,
              depending on the implementation. To get all, iterate up to 2^n_spins.
    """
    #check if final state is a state vector (ket)
    if state_psi.type != "ket":
        if state_psi.type == "oper":  
            #if receive the density matrix
            print("Warning: Input state appears to be a density matrix. Calculating probabilities from diagonal.")
            state_vector = np.sqrt(np.diagonal(state_psi.full())) #sqrt of diagonal being amplitude
            #here assumed pure state, may need more robust way if get mixed state (is it possible??)
        else: 
            raise ValueError(f"Final state type {state_psi.type} is not supported for probability calculation.")
    else:
        state_vector = state_psi.full().flatten() #shape: (2^n_spins, 1) -> (2^n_spins,)
    
    expected_dim = 2**n_spins
    if state_vector.shape[0] != expected_dim:
        raise ValueError(f"State vector dimension {state_vector.shape[0]} does not match 2^n_spins = {expected_dim}")
    
    prob_dist = {}
    for idx in range(expected_dim):
        #convert index "idx" to binary stirng representation
        #pad with leading zeros to ensure it has n_spins bits
        bitstring = format(idx, f"0{n_spins}b")
        amplitude = state_vector[idx]
        probabiility = abs(amplitude)**2
        prob_dist[bitstring] = probabiility

    #check normalisation
    total_prob = sum(prob_dist.values())
    if not np.isclose(total_prob, 1.0, atol=1e-10):
        raise ValueError(f"Warning: Probabilities sum to {total_prob}, not 1.0. Possible numerical error.")
    return prob_dist

