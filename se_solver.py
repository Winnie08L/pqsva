import qutip
from typing import Callable, Any
import numpy as np

def evolve_schrodinger(h_ising: qutip.Qobj, 
                       h_cst: qutip.Qobj, 
                       init_state: qutip.Qobj, 
                       evol_time:  int, 
                       schedule: Callable,
                       time_step: int = 10,
                       operator_list: Any | None = None)-> qutip.Qobj:
    #for time evolution of state psi, from time 0 to T
    #need changes: hamiltonian should be time-dependent->should be a list of Qobj 
    #with s at each time steps?
    hamiltonian = [[h_ising, schedule], [h_cst, (1-schedule)]]
    tlist = np.arange(0, evol_time, step = time_step)
    result = qutip.sesolve(H=hamiltonian, psi0= init_state, tlist=tlist, e_ops=operator_list)
    return result.states