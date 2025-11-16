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
        #should note that \sigma_i * \sigma_j is actually I*I*...*I_{i-1}*\sigma_i*\sigma_j*I*...*I
        identity_ops_copy[i] = qutip.sigmaz()
        H_cst += h_i * qutip.tensor(identity_ops_copy)

    return H_cst

def evolve_schrodinger(h_ising: Qobj, 
                       h_cst: Qobj, 
                       init_state: Qobj, 
                       evol_time:  int, 
                       schedule: Callable,
                       time_step: int = 10,
                       operator_list: Any | None = None)->Qobj:
    #for time evolution of state psi, from time 0 to T
    #need changes: hamiltonian should be time-dependent->should be a list of Qobj 
    #with s at each time steps?
    hamiltonian = [[h_ising, schedule], [h_cst, (1-schedule)]]
    tlist = np.arange(0, evol_time, step = time_step)
    result = sesolve(H=hamiltonian, psi0= init_state, tlist=tlist, e_ops=operator_list)
    return result.states
