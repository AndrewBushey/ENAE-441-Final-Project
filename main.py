import matplotlib.pyplot as plt
import numpy as np
import scipy


# project constants
mu = 3.986004418e14     # m^3 / s^2
omega = 7.292115e-5     # rad / s




def get_site(t, r_site):
    angle = omega * t

    rot = np.array([[np.cos(angle), -np.sin(angle), 0],
                     [np.sin(angle),  np.cos(angle), 0],
                    [0,               0,             1]])

    return rot @ r_site




def get_a(X): # we have it
    x, y, z = X[:3, 0]

    r = np.linalg.norm(X[:3, 0])

    zero = np.zeros((3,3))
    identity = np.eye(3)
    dynamics = np.array([[mu*(3*x^2 - r^2)/r^5, (3*mu*x*y)/r^5, (3*mu*x*z)/r^5], [(3*mu*x*y)/r^5, mu*(3*y^2 - r^2)/r^5, (3*mu*y*z)/r^5], [(3*mu*z*z)/r^5, (3*mu*y*z)/r^5, mu*(3*z^2 - r^2)/r^5]])
    A = np.block([[zero, identity], [dynamics, zero]])

    return A



def predict(X_minus, P_minus, R, R_site, dt):

    Q = np.zeros((len(X_minus), len(X_minus))       # this needs fixed

    A = get_a(X_minus)
    F = scipy.linalg.expm(A*dt)

    X_plus = F*X_minus
    P_plus = F @ P_minus @ F.T + Q

return (X_plus, P_plus)



def propagate_state_and_F(t_prev, t_curr, X_prev): #added propagation of state, F
    if np.isclose(t_curr, t_prev):
        return X_prev.copy(), np.eye(6)
        
    Z0 = np.concatenate([X_prev, np.eye(6).flatten()])
    sol = solve_ivp(
        _augmented_ode,
        t_span=(t_prev, t_curr),
        y0=Z0,
        method='RK45',
        rtol=1e-11,
        atol=1e-11
    )
    Z_final = sol.y[:, -1]
    X_pred = Z_final[0:6]
    F_k = Z_final[6:42].reshape((6, 6))
    return X_pred, F_k



def get_Q_k(dt, sigma_accel=1e-9):
    """
    Constructs a 6x6 discrete-time process noise covariance matrix Q_k using
    continuous white-noise acceleration (CWNA) discretization:
      Gamma = [0; I_3], W = sigma_accel^2 * I_3
      Q_k = [[(dt^3 / 3)*W, (dt^2 / 2)*W],
             [(dt^2 / 2)*W,  dt * W      ]]
    Note: Tune `sigma_accel` [km/s^2] during filter implementation/debugging.
    """
    W = (sigma_accel**2) * np.eye(3)
    Q = np.zeros((6, 6))
    Q[0:3, 0:3] = (dt**3 / 3.0) * W
    Q[0:3, 3:6] = (dt**2 / 2.0) * W
    Q[3:6, 0:3] = (dt**2 / 2.0) * W
    Q[3:6, 3:6] = dt * W
    return Q


