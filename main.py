import matplotlib.pyplot as plt
import numpy as np
import scipy


# project constants
mu = 3.986004418e14     # m^3 / s^2
omega = 7.292115e-5     # rad / s




def load_numpy_data(file_path):
    import os

    cur_dir = os.path.dirname(os.path.abspath(__file__)) + "/"
    data = np.load(cur_dir + file_path, allow_pickle=True)
    print(f"Loaded data from {file_path}")
    return data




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




def get_h(blank):
    R_site = np.zeros((3,1))

    rx = R_site[0,0]
    ry = R_site[1,0]
    rz = R_site[2,0]

    dx = x-rx
    dy = y-ry
    dz = z-rz

    rho = np.sqrt(dx**2 + dy**2 + dz**2)

    vx = xdot + omega*ry
    vy = ydot - omega*rx
    vz = zdot

    rhodot = (dx*vx + dy*vy + dz*vz)/rho

    # H matrix
    Htop = np.array([[(dx)/rho, (dy)/rho, (dz)/rho, 0 ,0, 0]])
    Hbottom = np.array([[vx/rho - rhodot*dx/rho**2, vy/rho - rhodot*dy/rho**2, vz/rho - rhodot*dz/rho**2, dx/rho, dy/rho, dz/rho]])
    H = np.bH = np.vstack((Htop, Hbottom))




def predict(X_minus, P_minus, R, R_site, dt):

    Q = np.zeros((len(X_minus), len(X_minus)))       # this needs fixed

    A = get_a(X_minus)
    F = scipy.linalg.expm(A*dt)

    X_plus = F*X_minus
    P_plus = F @ P_minus @ F.T + Q

    return (X_plus, P_plus)





def update():

    # get H matrix at current time
    H = get_h(blank)

    # predict new measurment
    Z_pred = H @ X

    # get kalman gain
    S = H @ P_pred @ H.T + R
    K = np.linalg.solve(S, H @ P_pred).T

    # get measurement residual
    residual = Y[K] - H @ x_minus

    # update mean using gain and measurement residual
    x_updated = x_plus + K @ residual

    pass





## start running filter

data = load_numpy_data('Project-Measurements-East.npy')
time = data[:,0]
station_id = data[:,1]
rho_measurment = data[:,2]
rho_dot_measurement = data[:,3]

for i in range(len(data)):
    t = time[i]
    station = station_id[i]
    rho = rho_measurment[i]
    rho_dot = rho_dot_measurement[i]

    if i == 0:
        dt = 0
    else:
        dt = time[i] - time[i-1]