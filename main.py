import matplotlib.pyplot as plt
import numpy as np
import scipy




# project constants
mu = 3.986004418e14     # m^3 / s^2
omega = 7.292115e-5     # rad / s


# switch for part 3 where there is no update yet
measurment = True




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




def kalman(X, P, dt, data):

    # pull variables from data
    time = data[0]
    station_id = data[1]
    rho_measurment = data[2]
    rho_dot_measurement = data[3]

    # reshape p
    P = np.reshape(P, (6,6))

    # propigate state to get states right at measurment
    X_minus, P_minus = predict(X, P, dt)

    if measurment == True:
        # update state with new measurment
        X_plus, P_plus = update(X_minus, P_minus, station_id, rho_measurment, rho_dot_measurement)
        
        return [X_minus, P_minus.flatten(), X_plus, P_plus.flatten()]
    else:
        return [X_minus, P_minus.flatten(), np.zeros(np.size(X)), np.zeros(np.size(P))]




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




## start running filter
data = load_numpy_data('Project-Measurements-East.npy')

X_minus = np.zeros(len(data), 6)
P_minus = np.zeros(len(data), 36)

X_plus = np.zeros(len(data), 6)
P_plus = np.zeros(len(data), 36)

for i in range(len(data)):

    # get delta time
    if i == 0:
        dt = 0
    else:
        dt = data[i,0] - data[i-1,0]

    [X_minus, P_minus, X_plus, P_plus] = kalman(X_plus[i-1,:], P_plus[i-1,:], dt, data[i,:])

# plotting code for problem 3
plot3(P_minus)