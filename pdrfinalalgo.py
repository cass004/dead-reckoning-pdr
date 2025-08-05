import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import linalg as la
import mpl_toolkits.mplot3d.axes3d as p3

# === Load Dataset ===
file_path = "/Users/aadyamohanty/Desktop/dead reckoning/pajaraca IEZ main dataset/conf-3333-coleta04-02-06-21-5ds_03.csv"
df = pd.read_csv(file_path, header=None, sep=',', names=[
    't', 'ax1', 'ay1', 'az1', 'gx1', 'gy1', 'gz1', 'ax2', 'ay2', 'az2', 'gx2', 'gy2', 'gz2'
])

g = 9.81  # m/s^2
acc_range = 3  # MPU6050 setting: 0=2g, 3=16g
gyro_range = 3  # 0=250 deg/s, 3=2000 deg/s
sensor_id = 2  # Select sensor 1 or 2

acc_scale = [16384, 8192, 4096, 2048][acc_range]
gyro_scale = [131, 65.5, 32.8, 16.4][gyro_range]

if sensor_id == 1:
    acc_data = df[['ax1', 'ay1', 'az1']].values.T / acc_scale * g
    gyro_data = np.deg2rad(df[['gx1', 'gy1', 'gz1']].values.T / gyro_scale)
else:
    acc_data = df[['ax2', 'ay2', 'az2']].values.T / acc_scale * g
    gyro_data = np.deg2rad(df[['gx2', 'gy2', 'gz2']].values.T / gyro_scale)

sample_count = acc_data.shape[1]
gravity = np.array([[0.0], [0.0], [g]])

# === Sensor Bias Calibration ===
gyro_bias = np.mean(gyro_data[:, :200], axis=1, keepdims=True)
acc_bias = np.zeros((3, 1))

# === Initial Orientation Estimation ===
acc_avg = np.mean(acc_data[:, :200], axis=1, keepdims=True)
pitch = -np.arcsin(acc_avg[0] / g)
roll = np.arctan2(acc_avg[1], acc_avg[2])
yaw = 0.0

# Initial rotation matrix
R = np.array([
    [np.cos(pitch)*np.cos(yaw), np.sin(roll)*np.sin(pitch)*np.cos(yaw)-np.cos(roll)*np.sin(yaw), np.cos(roll)*np.sin(pitch)*np.cos(yaw)+np.sin(roll)*np.sin(yaw)],
    [np.cos(pitch)*np.sin(yaw), np.sin(roll)*np.sin(pitch)*np.sin(yaw)+np.cos(roll)*np.cos(yaw), np.cos(roll)*np.sin(pitch)*np.sin(yaw)-np.sin(roll)*np.cos(yaw)],
    [-np.sin(pitch), np.sin(roll)*np.cos(pitch), np.cos(roll)*np.cos(pitch)]
])
R_prev = R.copy()

# === Allocate Storage ===
velocity = np.zeros((3, sample_count))
position = np.zeros((3, sample_count))
acc_nav = np.zeros((3, sample_count))
heading = np.zeros(sample_count)
distance = np.zeros(sample_count)

# === Stance Phase Detection ===
acc_mag = np.linalg.norm(acc_data, axis=0)
gyro_mag = np.linalg.norm(gyro_data, axis=0)

stationary = (9 < acc_mag) & (acc_mag < 11) & (gyro_mag < 0.6)
window = 10
for i in range(sample_count - window):
    stationary[i:i+window] = stationary[i] and stationary[i+window-1]

# === Kalman Filter Setup ===
P = np.zeros((9, 9))
Q = (np.diag([0.01]*3 + [0]*3 + [0.1]*3) * (1/100))**2
R_cov = np.diag([0.01]*3)**2
H = np.hstack([np.zeros((3, 6)), np.eye(3)])

# === Main Processing Loop ===
# === Main Processing Loop ===
# === Main Processing Loop ===
for t in range(1, sample_count):
    dt = 1 / 100

    # Ensure gyro_corrected is a column vector (3x1)
    gyro_corrected = gyro_data[:, t:t+1] - gyro_bias
    gyro_corrected = gyro_corrected.reshape(3, 1)  # Ensuring it's a (3, 1) column vector

    # Construct the skew matrix of the gyro data
    skew_omega = np.array([
        [0, -gyro_corrected[2, 0], gyro_corrected[1, 0]],
        [gyro_corrected[2, 0], 0, -gyro_corrected[0, 0]],
        [-gyro_corrected[1, 0], gyro_corrected[0, 0], 0]
    ])
    
    # Ensure skew_omega is (3, 3)
    print("Shape of skew_omega:", skew_omega.shape)  # It should print (3, 3)
    
    # Ensure R_prev is (3, 3) before update
    R_prev = R_prev.reshape(3, 3)  # Explicitly reshape R_prev to (3, 3)
    print("Shape of R_prev before update:", R_prev.shape)  # It should print (3, 3)
    
    # Compute the new rotation matrix
    R = R_prev @ (2 * np.eye(3) + dt * skew_omega) @ la.inv(2 * np.eye(3) - dt * skew_omega)
    
    # Ensure R is (3, 3)
    print("Shape of R after update:", R.shape)  # It should print (3, 3)
    
    # Update acceleration in the world frame
    acc_world = 0.5 * (R + R_prev) @ (acc_data[:, t:t+1] - acc_bias)

    # Update navigation acceleration
    acc_nav[:, t:t+1] = acc_world

    # Compute skew of acceleration
    S = np.array([
        [0, -acc_world[2, 0], acc_world[1, 0]],
        [acc_world[2, 0], 0, -acc_world[0, 0]],
        [-acc_world[1, 0], acc_world[0, 0], 0]
    ])

    # Velocity and position updates
    velocity[:, t:t+1] = velocity[:, t-1:t] + ((acc_nav[:, t:t+1] - gravity) + (acc_nav[:, t-1:t] - gravity)) * dt / 2
    position[:, t:t+1] = position[:, t-1:t] + (velocity[:, t:t+1] + velocity[:, t-1:t]) * dt / 2

    # Kalman propagation
    F = np.block([
        [np.eye(3), np.zeros((3, 3)), np.zeros((3, 3))],
        [np.zeros((3, 3)), np.eye(3), dt * np.eye(3)],
        [-dt * S, np.zeros((3, 3)), np.eye(3)]
    ])
    P = F @ P @ F.T + Q

    if stationary[t]:
        K = P @ H.T @ la.inv(H @ P @ H.T + R_cov)
        dx = K @ velocity[:, t:t+1]
        P = (np.eye(9) - K @ H) @ P

        delta_theta = dx[0:3]
        skew_theta = np.array([
            [0, -delta_theta[2, 0], delta_theta[1, 0]],
            [delta_theta[2, 0], 0, -delta_theta[0, 0]],
            [-delta_theta[1, 0], delta_theta[0, 0], 0]
        ])
        R = (2 * np.eye(3) + skew_theta) @ la.inv(2 * np.eye(3) - skew_theta) @ R
        velocity[:, t:t+1] -= dx[6:9]
        position[:, t:t+1] -= dx[3:6]

    # Update heading and rotation matrix
    heading[t] = np.arctan2(R[1, 0], R[0, 0])
    R_prev = R.copy()
    distance[t] = distance[t-1] + np.linalg.norm(position[0:2, t] - position[0:2, t-1])




# === Final Visualization ===
angle_offset = 0  # degrees
rot_mat = np.array([
    [np.cos(np.deg2rad(angle_offset)), -np.sin(np.deg2rad(angle_offset))],
    [np.sin(np.deg2rad(angle_offset)), np.cos(np.deg2rad(angle_offset))]
])
position_rot = rot_mat @ position[0:2, :]

# 2D Path
plt.plot(position_rot[0], position_rot[1], marker='>', markevery=100)
plt.plot(position_rot[0, 0], position_rot[1, 0], 'go')  # start
plt.plot(position_rot[0, -1], position_rot[1, -1], 'rx')  # end
plt.gca().set_aspect('equal')
plt.grid()
plt.show()

# Distance Info
start = position_rot[:, 0]
end = position_rot[:, -1]
total_displacement = np.linalg.norm(end - start)
print("Displacement:", round(total_displacement, 6))

step_distances = np.linalg.norm(np.diff(position_rot, axis=1), axis=0)
print("Total Distance Travelled:", round(np.sum(step_distances), 6))

# Altitude vs Horizontal Distance
plt.plot(distance, position[2])
plt.xlabel("Horizontal Distance (m)")
plt.ylabel("Altitude (m)")
plt.grid()
plt.show()

# 3D Trajectory
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(position_rot[0], position_rot[1], position[2])
plt.show()
