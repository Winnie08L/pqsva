from typing import List, bool
import numpy as np
import qutip
from config import ConstraintTuple

#here consider COPs with independent constraints, check independence of constraints
def _check_constraints_independence(constraints: List[ConstraintTuple])-> bool:
    #??? how to check indepdence of constriants when it is callable?
    #should change later-------------------------------------
    check = set.intersection(*constraints)
    return bool(check)


#check existance of feasible solutions
def _categorise_solution(
        state_psi: qutip.Qobj,
        constraints: List[ConstraintTuple],
        n_spins: int) -> dict[set]:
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
    
    infeasible = set()
    feasible = set()
    for idx in range(expected_dim):
        for check_func, _ in constraints:
            if not check_func(state_vector[idx]):
                infeasible.add(state_vector[idx])
            else: 
                feasible.add(state_vector[idx])
    return {"infeasible": infeasible, "feasible": feasible}



#----------------------------------------------
#thoughts: given a problem and its solution
#1. check constraints independence (assumed for pvsqa)
#2. check solution exists (automatically done by qutip, if no solution will raise error) 
#3.divide solution into feasible and infeasible part
#4. post processing to change infeasible into feasible
#......................................................

#need: get all solutions-->divide into feasible and infeasible, for infeasible ones use mapping




def greedy_post_processing_logic(
        sigma_prime: qutip.Qobj, 
        Q_prime: np.ndarray,
        n_spins: int) -> qutip.Qobj:
    """
    Greedy post-processing logic for PVSQA.

    Parameters:
    sigma_prime (Qobj): Input spin configuration (values ±1).
    Q_prime (np.ndarray): Hamiltonian for the problem instance. Defined as H_ising + H_cst.
    n_spins (int): Number of spins in the problem instance.

    Returns:
    sigma (Qobj): Processed spin configuration (values ±1).
    """

    # Convert spin configuration to binary
    #sigma_prime should be taken from infeasible solutions if running in the real case
    x = (sigma_prime.full() + 1) // 2

    f = True
    while f:
        delta_Q = np.zeros(n_spins)
        
        for i in range(n_spins):
            # Calculate energy change flip x[i]
            delta_x = 1 - 2 * x[i]
            delta_Q[i] = delta_x * (Q_prime[i, :] @ x + Q_prime[:, i] @ x - Q_prime[i, i] * x[i])

        # Find the best spin flip
        j = np.argmin(delta_Q)

        if delta_Q[j] < 0:
            x[j] = 1 - x[j]  # flip spin
        else:
            f = False

    # Convert binary configuration back to spins
    sigma = 2 * x - 1
    return qutip.Qobj(sigma)


def greedy_post_processing(
        state_psi:qutip.Qobj,
        constraints: list[ConstraintTuple],
        Hamiltonian: qutip.Qobj,
        n_spins: int
) -> qutip.Qobj:
    """
    Greedy post-processing algorithm for PVSQA.

    Parameters:
    state_psi (Qobj): Resultant state after time evolution.
    constraints (list[ConstraintTuple]): List of constraints for the problem instance.
    Hmailtonian (Qobj): Hamiltonian for the problem instance.
    n_spins (int): Number of spins in the problem instance.

    Returns:
    feasible_solutions (Qobj): Processed list of feasible solutions..
    """
    if not _check_constraints_independence(constraints):
        raise ValueError("The constraints on this problem are not independent, " \
        "greedy post processing cannot be applied.")
    
    result_dict = _categorise_solution(state_psi, constraints, n_spins)
    infeasible_solutions = result_dict["infeasible"]
    feasible_solutions = list(result_dict["feasible"])
    Q_prime = Hamiltonian.full()

    for sigma_prime in infeasible_solutions:
        sigma = greedy_post_processing_logic(
            sigma_prime,
            Q_prime,
            n_spins
        )
        feasible_solutions.append(sigma)
    
    return qutip.Qobj(feasible_solutions)

