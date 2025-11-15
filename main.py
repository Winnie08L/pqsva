import numpy as np
import problem_instances.max_cut as max_cut_instance
import config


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
        edge_probability = config.edge_probability
    )
    #get hamiltonian
    obj_hamiltonian = hamiltonian_module.get_obj_hamiltonian(config.n_spins)
    cst_hamiltonian = hamiltonian_module.get_cst_hamiltonian(graph)

    #initial state prep?
    initial_state = hamiltonian_module.get_initial_state(config.n_spins)

    #initial schedule function
    #see how it is updated, then decide whether to write get_initial_schedule AND update_schedule
    #OR just write one get_schedule which can initialise and update
    #see what param needed, read paper to find
    schedule_function =hamiltonian_module.get_initial_schedule()





if __name__ == "__main__":
    main()