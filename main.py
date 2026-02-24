import numpy as np
import qutip
from typing import List

import config
import utils
import se_solver
from problem_instances import max_cut
from post_processor import post_processing_logic
from classical_optimiser import optimiser

def main():
    """
    Main execution flow for the pVSQA algorithm.
    """
    print("Starting pVSQA algorithm...")
    
    # --- Configuration ---
    N_SPINS = 4 # Small size for testing
    EDGE_PROB = 1.0 # Fully connected for testing
    OPERATION_TIME = 10.0
    R_PERCENT = 100.0 # Default r=100
    A_PARAM = 2.0  # Constraint Penalty for Hamiltonian
    A_PRIME = 5.0  # Constraint Penalty for Post-Processing (Q')
    
    # 1. Define Problem
    print(f"Defining MaxCut/GPP problem with N={N_SPINS}...")
    conf = max_cut.generate_instance(
        n_nodes=N_SPINS, 
        edge_probability=EDGE_PROB,
        A=A_PARAM,
        A_prime=A_PRIME
    )
    
    # 2. Get Hamiltonians
    print("Constructing Hamiltonians...")
    H_obj = utils.get_obj_hamiltonian(conf)
    H_cst = utils.get_constraint_hamiltonian(conf)
    H_q = utils.get_fluctuation_hamiltonian(conf)
    
    # Total Ising Hamiltonian for Solver (H_Ising + A * H_cst)
    # The paper says H_Ising = H_obj + H_cst.
    # Our config.A is already inside H_cst.
    H_Ising = H_obj + H_cst
    
    # 3. Prepare Q' for Post-Processing
    # Q' = H_obj + A' * H_cst_raw
    # We use the classical parameters J, h for efficiency and correctness in GPP.
    print("Extracting classical parameters for Q'...")
    J_prime, h_prime = utils.get_classical_ising_parameters(conf, A_prime=A_PRIME)
    
    # 4. Initial State (Ground state of H_q)
    # H_q = - sum sigma_x. Ground state is |+>|+>...|+> (eigenvalue -N)
    # qutip.sigmax() has eigenstates |+> and |->. 
    # If H_q = - sigma_x, ground state is |+>.
    # |+> = (1/sqrt(2)) * (|0> + |1>)
    print("Initializing state...")
    # Create |+> for one qubit
    ket_plus = (qutip.basis(2,0) + qutip.basis(2,1)).unit()
    initial_state = qutip.tensor([ket_plus]*N_SPINS)
    
    # 5. Objective Function for Optimizer
    def calculate_energy(schedule_params: List[float]) -> float:
        # a. Time Evolution
        psi_final = se_solver.solve_schrodinger(
            initial_state=initial_state,
            ising_hamiltonian=H_Ising,
            fluctuation=H_q,
            schedule_parameters=schedule_params,
            operation_time=OPERATION_TIME
        )
        
        # b. Get Probability Distribution
        prob_dist = utils.get_configuration_distribution(psi_final, N_SPINS)
        
        # c. Renormalize (Post-Processing)
        # Wrap post-processor
        def pp_func(sigma: str) -> str:
            res = post_processing_logic.greedy_post_processing(
                sigma_prime=sigma,
                J=J_prime,
                h=h_prime,
                n_spins=N_SPINS
            )
            return res
            
        renorm_dist = utils.get_renormalised_distribution(
            raw_prob_dist=prob_dist,
            post_processor=pp_func,
            objective_hamiltonian=H_obj, # Cost uses ONLY H_obj (without penalty)
            r=R_PERCENT
        )
        
        # d. Calculate Expectation Energy
        # E = sum p(sigma) * C(sigma)
        total_energy = 0.0
        for sigma, prob in renorm_dist.items():
            cost = utils.calculate_cost(sigma, H_obj)
            total_energy += prob * cost
            
        # d. Calculate Expectation Energy
        # E = sum p(sigma) * C(sigma)
        total_energy = 0.0
        for sigma, prob in renorm_dist.items():
            cost = utils.calculate_cost(sigma, H_obj)
            total_energy += prob * cost
            
        # print(f"Params: {schedule_params}, Energy: {total_energy:.4f}")
        
        return total_energy

    # 6. Run Optimization
    print("Starting optimization loop...")
    initial_guess = [0.5, 0.5] # [s1, s2]
    # s1, s2 in [0, 1]
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    
    # Use COBYLA for robustness
    opt_params, min_energy = optimiser.optimize_schedule(
        objective_function=calculate_energy,
        initial_parameters=initial_guess,
        method="COBYLA", 
        bounds=bounds
    )
    
    print("\noptimization Complete!")
    print(f"Optimal Parameters [s1, s2]: {opt_params}")
    print(f"Minimum Energy: {min_energy:.6f}")
    
    # Verify Constraints on final result?
    # Renormalization ensures we only look at feasible solutions (if any found).
    # MaxCut Max Energy (Min Hamiltonian) would be -TotalEdges (if all cuts).
    # For N=4 fully connected, Edges=6. Max Cut is bipartite 2 vs 2.
    # Cuts = 4 edges. 2 internal edges.
    # Energy = (+1)*2 + (-1)*4 = -2. 
    # Wait, H_obj = sum J sigma sigma. Uncut=+1, Cut=-1.
    # Min H_obj = -2? 
    # Let's see. 4 nodes. 0,1 vs 2,3.
    # Edges: (0,1) same->+1. (0,2) diff->-1. (0,3) diff->-1.
    # (1,2) diff->-1. (1,3) diff->-1. (2,3) same->+1.
    # Total: 1 -1 -1 -1 -1 +1 = -2.
    # So target is -2.0.

if __name__ == "__main__":
    main()
