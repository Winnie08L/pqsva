import qutip
from typing import Callable, Any, List, Union
import numpy as np
from qutip import sesolve, Qobj

def evolve_schrodinger(h_ising: qutip.Qobj, 
                       h_q: qutip.Qobj, 
                       init_state: qutip.Qobj, 
                       evol_time:  int, 
                       schedule: Callable,
                       time_step: int = 10,
                       operator_list: Any | None = None)-> qutip.Qobj:
    #for time evolution of state psi, from time 0 to T
    #need changes: hamiltonian should be time-dependent->should be a list of Qobj 
    #with s at each time steps?
    hamiltonian = schedule * h_ising + (1- schedule) * h_q
    tlist = np.arange(0, evol_time, step = time_step)
    result = qutip.sesolve(H=hamiltonian, psi0= init_state, tlist=tlist, e_ops=operator_list)
    return result.states

def solve_schrodinger(
    initial_state: Qobj,
    ising_hamiltonian: Qobj,
    fluctuation: Qobj,
    schedule_parameters: List[float],
    operation_time: float
) -> Qobj:
    """
    Solves the Schrodinger equation for pVSQA with Linear Schedule.
    
    H(t) = s(t) H_Ising + (1 - s(t)) H_q
    s(t) = s1 + (s2 - s1) * (t / T)
    
    Args:
        initial_state: psi(0)
        ising_hamiltonian: H_ising
        fluctuation: H_q
        schedule_parameters: [s1, s2]
        operation_time: T
    
    Returns:
        Qobj: Final state vector psi(T)
    """
    
    s1, s2 = schedule_parameters
    T = operation_time
    
    # H(t) = [s1 + (s2-s1)t/T] H_I + [1 - s1 - (s2-s1)t/T] H_q
    #      = s1 H_I + (s2-s1)/T * t * H_I + (1-s1) H_q - (s2-s1)/T * t * H_q
    #      = [s1 H_I + (1-s1) H_q] + t * [(s2-s1)/T * (H_I - H_q)]
    
    # Let H_const = s1 H_I + (1-s1) H_q
    # Let H_linear = (s2-s1)/T * (H_I - H_q)
    # H(t) = H_const + t * H_linear
    
    H_const = s1 * ising_hamiltonian + (1.0 - s1) * fluctuation
    diff_H = ising_hamiltonian - fluctuation
    coeff_linear = (s2 - s1) / T
    H_linear = coeff_linear * diff_H
    
    # Time dependent Hamiltonian for qutip: [H_const, [H_linear, 't']]
    # OR [H_const, [H_linear, coeff_func]]
    
    H_tdep = [H_const, [H_linear, 't']]
    
    # Time points
    tlist = np.linspace(0, T, 100) # 100 steps
    
    result = sesolve(H_tdep, initial_state, tlist)
    
    return result.states[-1]