import matplotlib.pyplot as plt
import numpy as np
import scipy




# project constants
mu = 3.986004418e14     # m^3 / s^2
omega = 7.292115e-5     # rad / s
sites = np.array([1, 2, 3])


# switch for part 3 where there is no update yet
measurment = True




def load_numpy_data(file_path):
    import os

    cur_dir = os.path.dirname(os.path.abspath(__file__)) + "/"
    data = np.load(cur_dir + file_path, allow_pickle=True)
    print(f"Loaded data from {file_path}")
    return data




def get_site(t, site_number):
    r_site = np.zeros((3,1))

    if site_number == 1:
        r_site = r1

    elif site_number == 2:
        r_site = r2

    elif site_number == 3:
        r_site = r3

    angle = omega * t

    rot = np.array([[np.cos(angle), -np.sin(angle), 0],
                    [np.sin(angle),  np.cos(angle), 0],
                    [0,               0,             1]])

    return rot @ r_site




def get_a(X):
    x, y, z = X[:3].flatten()

    r = np.linalg.norm(X[:3, 0])

    zero = np.zeros((3, 3))
    identity = np.eye(3)
    dynamics = np.array([[mu*(3*x**2 - r**2)/r**5, (3*mu*x*y)/r**5,         (3*mu*x*z)/r**5],
                         [(3*mu*x*y)/r**5,         mu*(3*y**2 - r**2)/r**5, (3*mu*y*z)/r**5],
                         [(3*mu*x*z)/r**5,         (3*mu*y*z)/r**5,         mu*(3*z**2 - r**2)/r**5]])
    
    A = np.block([[zero, identity], [dynamics, zero]])

    return A




def get_h(X, t, station_id):
    x, y, z, xdot, ydot, zdot = X[:, 0]

    R_site = get_site(t, sites[station_id])

    rx = R_site[0,0]
    ry = R_site[1,0]
    rz = R_site[2,0]

    dx = x-rx
    dy = y-ry
    dz = z-rz

    vx = xdot + omega*ry
    vy = ydot - omega*rx
    vz = zdot

    rho = np.sqrt(dx**2 + dy**2 + dz**2)
    rhodot = (dx*vx + dy*vy + dz*vz)/rho

    # H matrix
    Htop = np.array([[(dx)/rho, (dy)/rho, (dz)/rho, 0 ,0, 0]])
    Hbottom = np.array([[vx/rho - rhodot*dx/rho**2, vy/rho - rhodot*dy/rho**2, vz/rho - rhodot*dz/rho**2, dx/rho, dy/rho, dz/rho]])
    H = np.vstack((Htop, Hbottom))

    Z_pred = np.array([[rho], [rhodot]])

    return Z_pred, H
    
    
    
    
def propagate_LTV(X_0, x_dot_fcn, A_fcn, dt):

    n = len(X_0)

    def zdot(t, z):
        X = z[:n]
        phi = z[n:].reshape(n, n)

        z_dot = np.zeros(n + n**2)
        z_dot[:n] = x_dot_fcn(t, X)
        z_dot[n:] = (A_fcn(X) @ phi).flatten()
        return z_dot

    z0 = np.zeros(n + n**2)
    z0[:n] = X_0
    z0[n:] = np.eye(n).flatten()

    solution = scipy.integrate.solve_ivp(zdot, (0, dt), z0, rtol=1e-11, atol=1e-11)

    z_final = solution.y[:, -1]
    X_t = z_final[:n]
    phi_t = z_final[n:].reshape(n, n)

    return X_t, phi_t




def x_dot(t, X):

    # dynamics
    r = np.linalg.norm(X[:3])
    xdot = np.concatenate([X[3:], -mu * X[:3] / r**3])

    return xdot

  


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




def predict(X, P, dt):
    X_prop, F = propagate_LTV(X.flatten(), x_dot, get_a, dt)

    X_minus = X_prop.reshape(6, 1)
    P_minus = F @ P @ F.T + get_Q_k(dt)

    return X_minus, P_minus





def update(X_minus, P_minus, time, station_id, rho_measurment, rho_dot_measurement):

    # get H matrix and predicted measurement at current time
    Z_pred, H = get_h(X_minus, time, station_id)

    # get kalman gain
    S = H @ P_minus @ H.T + R
    K = np.linalg.solve(S, H @ P_minus).T

    # get measurement residual
    Y = np.array([[rho_measurment], [rho_dot_measurement]])
    residual = Y - Z_pred

    # update mean using gain and measurement residual
    X_plus = X_minus + K @ residual

    # update covariance
    I_KH = np.eye(6) - K @ H
    P_plus = I_KH @ P_minus @ I_KH.T + K @ R @ K.T

    return X_plus, P_plus




def kalman(X, P, dt, data):

    # pull time from data
    time = float(data[0])

    # form x and p back into a vector and matrix respectivly
    X = np.reshape(X, (6, 1))
    P = np.reshape(P, (6, 6))

    # propagate to get states at measurement
    X_minus, P_minus = predict(X, P, dt)

    if measurment:
        station_id = int(data[1])
        rho_measurment = float(data[2])
        rho_dot_measurement = float(data[3])
        X_plus, P_plus = update(X_minus, P_minus, time, station_id, rho_measurment, rho_dot_measurement)

    else:
        # no update so updated state equals predicted state
        X_plus, P_plus = X_minus, P_minus

    return [X_minus.flatten(), P_minus.flatten(), X_plus.flatten(), P_plus.flatten()]




def plot3(P_minus, data):

    # get time at each measurment (correlates to each k)
    time = data[:,0]

    # reform P into matrix
    P_minus = np.reshape(P_minus, (6,6))

    labels = ['x', 'y', 'z', 'xdot', 'ydot', 'zdot']
    units = ['Position (m)', 'Position (m)', 'Position (m)', 'Velocity (m/s)', 'Velocity (m/s)', 'Velocity (m/s)']

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))

    for i in range(6):
        row = i // 3
        col = i % 3

        # 3*sigma standard deviation
        std = 3 * np.sqrt(P_minus[:, i, i])

        # plot 3*sigma bounds around mean zero
        ax[row, col].plot(time, np.zeros(len(time)), color='black')
        ax[row, col].fill_between(time, -std, std,color='red', alpha=0.35)
        ax[row, col].set_title(labels[i])
        ax[row, col].set_ylabel(units[i])
        ax[row, col].set_xlabel('Time (s)')
        ax[row, col].grid(True)

    plt.tight_layout()
    plt.show()




def main():

    # load data
    data = load_numpy_data('Project-Measurements-Easy.npy')

    X_minus = np.zeros((len(data), 6))
    P_minus = np.zeros((len(data), 36))

    X_plus = np.zeros((len(data), 6))
    P_plus = np.zeros((len(data), 36))

    for i in range(len(data)):

        # get delta time and the previous estimate
        if i == 0:
            dt = float(data[i, 0]) - T0
            X_prev, P_prev = np.asarray(X0, float), np.asarray(P0, float)
        else:
            dt = float(data[i, 0] - data[i-1, 0])
            X_prev, P_prev = X_plus[i-1, :], P_plus[i-1, :]

        X_minus[i], P_minus[i], X_plus[i], P_plus[i] = kalman(X_prev, P_prev, dt, data[i, :])

    # plotting code for problem 3
    plot3(P_minus, data)


if __name__ == '__main__':
    main()