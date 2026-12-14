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




def get_a(X):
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








def update()