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

