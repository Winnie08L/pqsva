import numpy as np
import problem_instances.max_cut as max_cut_instance
import config
import utils
from post_processor import post_processing_logic


def main():
    """
    Main execution flow for the pVSQA algorithm.
    """
    print("Starting pVSQA algorithm...")

    """1.define the problem and get the configuration"""
    print("Defining problem instance...")
    #suppose working on max-cut problem for now
    graph = max_cut_instance.generate_instance(
        n_nodes = config.n_spins,
        edge_probability = config.edge_probability,
        constraints = config.constraints
    )
    #get hamiltonian
    #hamiltonian module in utils.py? or a seperate .py inside utils FOLDER?
    obj_hamiltonian = hamiltonian_module.get_obj_hamiltonian(max_cut_instance)
    cst_hamiltonian = hamiltonian_module.get_constraint_hamiltonian(max_cut_instance)
    transverse_hamiltonian = hamiltonian_module.get_fluctuation_hamiltonian(graph)

    #initial state prep?
    initial_state = hamiltonian_module.get_initial_state(config.n_spins)

    #initial schedule function
    #see how it is updated, then decide whether to write get_initial_schedule AND update_schedule
    #OR just write one get_schedule which can initialise and update
    #see what param needed, read paper to find
    schedule_function =hamiltonian_module.get_initial_schedule()

    """2.time evolve state"""
    print("Time evolving state...")
    evolved_state = se_solver.solve_schrodinger(
        initial_state = initial_state,
        ising_hamiltonian = obj_hamiltonian + cst_hamiltonian,
        fluctuation = transverse_hamiltonian,
        schedule_function = schedule_function,
        operation_time = operation_time
    ) #should define operation time somewhere...

    """3.calculate probability distribution"""
    prob_dist = utils.get_configuration_distribution(
        n_spins = config.n_spins,
        state_psi = evolved_state
    )

    """4.start post processing"""
    print("Start post processing...")
    processed_solution = post_processing_logic.post_process_result(
        state_psi = evolved_state,
        #what inputs are needed?
        hamiltonian = obj_hamiltonian + cst_hamiltonian
    )
    if processed_solution is None:
        print("Post processing did not yield a valid solution.")
        return 

    renormalised_dist = utils.get_renormalised_dist(
        raw_prob_dist = prob_dist,
        processed_solution = processed_solution,
        renormalisation_factor = renormalisation_factor
        #this is r, should define it somewhere
    )

    """5.classical optimisation to update schedule function"""
    updated_schedule = optimiser.update_schedule_function(
        prob_dist = renormalised_dist,
        objective_hamiltonian = obj_hamiltonian
    )
    #gradient descent? powell method?


if __name__ == "__main__":
    main()