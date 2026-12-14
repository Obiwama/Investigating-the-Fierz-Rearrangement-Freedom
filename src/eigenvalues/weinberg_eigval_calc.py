"""Numerical utilities for bound-state energies and Weinberg eigenvalues.
 
This module operates on momentum-space nuclear interaction matrices. It includes
negative-energy kernel calculations, positive-energy calculations for uncoupled
and coupled partial waves, and selected binding-energy estimators.

Potential generation is not implemented here. Most functions expect a potential
matrix to have been prepared separately, along with momentum-grid information.
Momentum inputs are in fm^-1 and energy inputs are in MeV. At positive
energies, the attractive and repulsive branches are selected by the sign
of the imaginary part of each eigenvalue (as intended in this implementation).
The coupled-channel positive-energy routine is specific to the 3S1-3D1
channel. Potential generation and potential-file loading are not included.
Numerical operations are unchanged from the original implementation.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RectBivariateSpline
from scipy.integrate import quad
from scipy.optimize import minimize
import scipy.linalg as splin
# Constants
m_h2 = (1/41.47208) 
h2m = 41.47208
hc = 197.3
mass = 937.805

hbarc = 197.3269788
mn = 939.565378 / hbarc
mp = 938.272046 / hbarc
mu = mn * mp / (mn + mp)
mu2 = 2.*mu

#Dictionary for the quantum numbers for each partial wave in the SLLJT format for convenience
pw_dict = {"1s0" : "00001", "3s1" : "10010"
        , "3d1" : "12210", "e1" : "10210", "3d2" : "12220", "3d3" : "12230", "1d2" : "01221"
        ,"1p1" : "01110", "3p0" : "11101", "3p1" : "11111", "3p2" : "11121", "e2" : "11321"}


def ham_diag(V, momentum, weights):
    """Estimate a binding energy by diagonalizing a discretized Hamiltonian.

    Parameters
    ----------
    V : array_like, shape (M, M)
        Potential matrix on the supplied momentum grid.
    momentum : array_like, shape (M,)
        Momentum-grid points, in fm^-1.
    weights : array_like
        Quadrature weights, broadcast into the potential term.

    Returns
    -------
    float
        The first negative eigenvalue in the solver's returned ordering,
        multiplied by ``hbarc``.

    Notes
    -----
    The Hamiltonian is assembled using the precise elementwise operations in
    the original code. This routine assumes at least one negative eigenvalue;
    otherwise indexing the empty list raises ``IndexError``.
    """
    ngrid = len(momentum)

    H = np.array((np.identity(ngrid)/mu2 + V * weights) * momentum**2).astype(np.float64)

    eig = splin.eigvals(H).real

    bind_en = [hbarc * ev for ev in eig if ev<0][0]

    return bind_en

    
def bind_energy(V, momentum, weight):
    """Estimate a bound-state energy by minimizing a kernel determinant.

    Parameters
    ----------
    V : array_like, shape (N, N)
        Discretized momentum-space potential.
    momentum : array_like, shape (N,)
        Momentum-grid values, in fm^-1.
    weight : array_like, shape (N,)
        Quadrature weights.

    Returns
    -------
    float
        The energy parameter found by BFGS minimization, starting at -2.0.

    Notes
    -----
    For each trial energy E, the routine builds K(E) and minimizes
    ``abs(det(K(E) - I))``. It returns the optimizer's location without
    checking its success flag or the determinant residual.
    """
    N = len(momentum)
    #print(len(weight))
    #print(len(momentum))
    #print(np.shape(V))
    def determinant(E):
        """Return the absolute determinant residual at trial energy E."""
        
        K_mat = np.zeros((N, N))
        
        for i in range(N):
            for j in range(N):

                K_mat[i, j] =(2/np.pi) *  weight[j] * momentum[j]**2 * V[i, j] / (E - h2m * momentum[j]**2)    
        
        return np.abs(np.linalg.det(K_mat - np.eye(N)))


    res = minimize(determinant, x0 = -2.0, method = 'BFGS')
    return(res.x[0])

def g(p, p_prime, V_int):
    """Evaluate the weighted momentum-space kernel numerator.

    Parameters
    ----------
    p, p_prime : float
        First and second momentum arguments.
    V_int : scipy.interpolate.RectBivariateSpline
        Potential interpolator supporting ``ev(p, p_prime)``.

    Returns
    -------
    float or numpy.ndarray
        ``(2/pi) * m_h2 * p_prime**2 * V_int.ev(p, p_prime)``.
    """
    return (2/np.pi) * m_h2 * p_prime**2 * V_int.ev(p, p_prime)

def eigval_neg(V, momentum, weight, energies):
    """Calculate selected Weinberg eigenvalues at negative energies.

    Parameters
    ----------
    V : array_like, shape (N, N)
        Potential matrix on the supplied momentum grid.
    momentum : array_like, shape (N,)
        Momentum-grid values, in fm^-1.
    weight : array_like, shape (N,)
        Quadrature weights.
    energies : array_like
        Nonnegative energy magnitudes in MeV, used for evaluation at negative energy.

    Returns
    -------
    attractive : numpy.ndarray
        Largest algebraic eigenvalue of the kernel for each energy.
    repulsive : numpy.ndarray
        Smallest algebraic eigenvalue of the kernel for each energy.

    Notes
    -----
    This routine constructs a real kernel using a denominator of
    ``-m_h2 * energy - momentum**2``. It assumes the computed eigenvalues
    are real when assigning their extrema to real-valued output arrays.
    """
    
    N = len(momentum)
    
    attractive = np.zeros(len(energies))
    repulsive = np.zeros(len(energies))
    
    for ind, en in enumerate(energies):

        k0 = m_h2 * en
        k_mat = np.zeros((N, N))
        
        for i in range(N):
            for j in range(N):
                
                
                k_mat[i, j] = weight[j] * (2/np.pi) * m_h2 * momentum[j]**2 * V[i, j] / (-k0 - momentum[j]**2)
                
                
        eig = np.linalg.eigvals(k_mat)
        
        attractive[ind] = np.max(eig)
        repulsive[ind] = np.min(eig)
        

    return attractive, repulsive


def bind_en_eigval_neg(V, momentum, weight):
    """Find a negative-energy eigenvalue crossing near unity.

    Parameters
    ----------
    V : array_like, shape (N, N)
        Discretized potential matrix.
    momentum : array_like, shape (N,)
        Momentum-grid values, in fm^-1.
    weight : array_like, shape (N,)
        Quadrature weights.

    Returns
    -------
    energy : float
        Optimizer's energy parameter, initialized at 2.0.
    eigenvalue_estimate : float
        ``1 + abs(max_eigenvalue - 1)`` at the fitted energy.

    Notes
    -----
    The objective minimizes the absolute distance of the largest kernel
    eigenvalue from one, as used to locate a bound-state condition.
    The second return value is the residual plus one, not the raw eigenvalue.
    Optimizer success is not checked.
    """
    
    N = len(momentum)
    
   
    def mat_gen(en):
        """Return the distance of the leading kernel eigenvalue from one."""

        k0 = m_h2 * en
        k_mat = np.zeros((N, N))
        
        for i in range(N):
            for j in range(N):
                
                
                k_mat[i, j] = weight[j] * (2/np.pi) * m_h2 * momentum[j]**2 * V[i, j] / (-k0 - momentum[j]**2)
                
                
        eig = np.linalg.eigvals(k_mat)
        
        attractive = np.max(eig)
        #repulsive[ind] = np.min(eig)
        return abs(attractive - 1)

    res = minimize(mat_gen, x0 = 2.0, method = 'BFGS')

    return res.x[0], mat_gen(res.x[0])+1



def eigval_pos_uncoupled(V, pmax, N, energies):#, pot, R0, fpath = ''):
    """Calculate positive-energy eigenvalues for an uncoupled partial wave.

    Parameters
    ----------
    V : array_like, shape (M, M)
        Potential matrix sampled on an M-point Gauss-Legendre grid.
    pmax : float
        Upper momentum limit in fm^-1 for interpolation and quadrature.
    N : int
        Number of integration-grid points for the kernel calculation.
    energies : array_like
        Positive energy values in MeV at which to evaluate the kernel.

    Returns
    -------
    att, rep : tuple of numpy.ndarray
        Complex arrays of length ``len(energies)``. The original code selects
        the largest-magnitude eigenvalue with positive imaginary part for
        ``att``, and with negative imaginary part for ``rep``. This is the
        intended attractive/repulsive classification.

    Notes
    -----
    The potential is interpolated with ``RectBivariateSpline``. An additional
    row and column represent the on-shell momentum ``k0``. The term ``tail``
    implements the existing subtraction and complex on-shell contribution.
    Selection depends on nonempty positive- and negative-imaginary subsets;
    the code raises ``ValueError`` if either subset is empty.
    ``energies`` should avoid zero and the subtraction singularities.
    """
    
    # Interpolating the given potential
    N_pot = np.shape(V)[0]
    mom, wei = np.polynomial.legendre.leggauss(N_pot)
    mom_pot = (mom + 1) * pmax/2
    wei_pot = wei * pmax/2
    
    V_int = RectBivariateSpline(mom_pot, mom_pot, V)
    
    # Setting up the grid and weights for the matrix
    mom_int, wei_int = np.polynomial.legendre.leggauss(N)
    moment = (mom_int + 1) * pmax/2
    weight = wei_int * pmax/2

    att = np.zeros((len(energies)), dtype = 'complex')
    rep = np.zeros((len(energies)), dtype = 'complex')


    for ind, en in enumerate(energies):
        
        attractive = []
        repulsive = []
        
        k0 = np.sqrt(m_h2 * en)
        k_mat = np.zeros((N + 1, N + 1), dtype = 'complex')

        S = np.sum(weight/(k0**2 - moment**2))
        tail = np.arctanh(k0/pmax)/k0 - 1j * np.pi / (2*k0)
        
        for i in range(N):
            for j in range(N):
                
                k_mat[i, j] = weight[j] * (g(moment[i], moment[j], V_int)) / (k0**2 - moment[j]**2) 
                
        for j in range(N):
            
            k_mat[N, j] = weight[j] * (g(k0, moment[j], V_int)) / (k0**2 - moment[j]**2) 
            
        for i in range(N):
            
            k_mat[i, N] = g(moment[i], k0, V_int) * (-S + tail)
            
            
        k_mat[N, N] = g(k0, k0, V_int) * (-S + tail)

        eigvals = np.linalg.eigvals(k_mat)
        
        for eig in eigvals:
            
            if np.imag(eig) > 0:
                
                attractive.append(eig)
                
            elif np.imag(eig) < 0:
                
                repulsive.append(eig)
                
        att[ind] = max(attractive, key = abs)
        rep[ind] = max(repulsive, key = abs)

        
        
    #np.savetxt(fpath + "wein_eigvals_%s_R0_%.1f.txt" %(pot, R0), np.column_stack((att, rep)), header = "attractive  repulsive", 
    #      comments = "")
    
    return att, rep
                       
                       
def eigval_pos_coupled(V, pmax, N, energies):#, pot, R0, fpath = ''):
    """Calculate positive-energy eigenvalues for the coupled 3S1-3D1 channel.

    Parameters
    ----------
    V : array_like, shape (2*M, 2*M)
        Four-block 3S1-3D1 potential with blocks ordered as 00, 02, 20, 22.
    pmax : float
        Upper momentum limit in fm^-1 of the input and integration grids.
    N : int
        Number of integration-grid points in each coupled channel.
    energies : array_like
        Positive energy values in MeV at which to evaluate the kernel.

    Returns
    -------
    att, rep : tuple of numpy.ndarray
        Complex eigenvalue arrays. For each energy, ``att`` is the
        largest-magnitude eigenvalue with positive imaginary part, and
        ``rep`` the largest-magnitude eigenvalue with negative imaginary part.
        This is the intended attractive/repulsive classification.

    Notes
    -----
    The four potential blocks are interpolated independently. The kernel
    has dimension ``2*N + 2`` to include the on-shell contributions for
    both channels. The same subtraction term is used in each channel.
    The positive/negative imaginary-part classification is intentional;
    it should not be confused with a sign-of-real-eigenvalue rule.
    The routine assumes both selected eigenvalue subsets are nonempty.
    ``energies`` should avoid zero and the subtraction singularities.
    """
        
    att = np.zeros(len(energies), dtype = 'complex')
    rep = np.zeros(len(energies), dtype = 'complex')
    wein = np.zeros(len(energies), dtype = 'complex')
   
    # Interpolating the potential                   
    N_pot = int(np.shape(V)[0]/2)
    mom, wei = np.polynomial.legendre.leggauss(N_pot)
    mom_pot = (mom + 1) * pmax/2
    wei_pot = wei * pmax/2
    
    V_int = np.zeros((2 * N + 2, 2 * N + 2), dtype = 'object')
    
    V_int_00 = RectBivariateSpline(mom_pot, mom_pot, V[:N_pot, :N_pot])
    V_int_02 = RectBivariateSpline(mom_pot, mom_pot, V[:N_pot, N_pot:])
    V_int_20 = RectBivariateSpline(mom_pot, mom_pot, V[N_pot:, :N_pot])
    V_int_22 = RectBivariateSpline(mom_pot, mom_pot, V[N_pot:, N_pot:])
    
    V_int[:N+1, :N+1] = V_int_00
    V_int[:N+1, N+1:] = V_int_02
    V_int[N+1:, :N+1] = V_int_20
    V_int[N+1:, N+1:] = V_int_22
    
    # Setting up the grid
    mom_int, wei_int = np.polynomial.legendre.leggauss(N)
    moment = (mom_int + 1) * pmax/2
    weight = wei_int * pmax/2
    
    k_full = np.tile(moment, 2)
    w_full = np.tile(weight, 2)
    
    # Inserting a 0 to take into account the row/column when k'= k0
    k_full = np.insert(k_full, N, 0)
    w_full = np.insert(w_full, N, 0)
    
    for ind, en in enumerate(energies):
        
        attractive = []
        repulsive = []
        
        k0 = np.sqrt(en * m_h2)
        k_mat = np.zeros((2 * N + 2, 2 * N + 2), dtype = 'complex')

        S = np.sum(weight / (k0**2 - moment**2))
        tail = np.arctanh(k0/pmax)/k0 -1j * np.pi / (2*k0)

        for i in range(2 * N + 1):
            for j in range(2 * N + 1):
                
                if i == N or j == N:
                    k_mat[i, j] = 0
                    
                else:
                    k_mat[i, j] = w_full[j] * (g(k_full[i], k_full[j], V_int[i, j])) / (k0**2 - k_full[j]**2)
                    
                    
        for j in range(2 * N + 1):
            k_mat[N, j] = w_full[j] * (g(k0, k_full[j], V_int[N, j])) / (k0**2 - k_full[j]**2)
            k_mat[2*N+1, j] = w_full[j] * (g(k0, k_full[j], V_int[2*N+1, j])) / (k0**2 - k_full[j]**2)
            
            
        for i in range(2 * N + 1):
            k_mat[i, N] = g(k_full[i], k0, V_int[i, N]) * (-S + tail)
            k_mat[i, 2*N+1] = g(k_full[i], k0, V_int[i, 2*N+1]) * (-S + tail)
            
               
        k_mat[N, N] = g(k0, k0, V_int[N, N]) * (-S + tail)
        k_mat[N, 2*N+1] = g(k0, k0, V_int[N, 2*N+1]) * (-S + tail)
        k_mat[2*N+1, N] = g(k0, k0, V_int[2*N+1, N]) * (-S + tail)
        k_mat[2*N+1, 2*N+1] = g(k0, k0, V_int[2*N+1, 2*N+1]) * (-S + tail)
        
        eigvals = np.linalg.eigvals(k_mat)
        
        for eigval in eigvals:
            
            if np.imag(eigval) > 0:
                attractive.append(eigval)
                
            elif np.imag(eigval) < 0:
                repulsive.append(eigval)
            
            
        att[ind] = max(attractive, key = abs)
        rep[ind] = max(repulsive, key = abs)

        
    #np.savetxt(fpath + "wein_eigvals_%s_R0_%.1f.txt" %(pot, R0), np.column_stack((att, rep)), header = "attractive  repulsive", 
    #      comments = "")
    
    return att, rep


