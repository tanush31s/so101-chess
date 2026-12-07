import os
import time
import numpy as np
import pygame

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

URDF = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--lerobot--robot-urdfs/"
    "snapshots/1b184a0e9ea822b8f8bfd1382f3ae0b28e1bfad3/"
    "so101/so101_new_calib.urdf"
)

PORT = "/dev/ttyACM0"
ROBOT_ID = "leader_as_follower_1"

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

DEADZONE = 0.12
LINEAR_SPEED = 0.015
ANGULAR_SPEED = np.deg2rad(35.0)
MAX_OFFSET = 0.025
MAX_ANGLE = np.deg2rad(20.0)

LOOP_DT = 0.02
PRINT_INTERVAL = 0.2

# L1 is the movement clutch.
DEADMAN_BUTTON = 4

# Controller-side joint rate limit, degrees per update.
MAX_JOINT_STEP = 0.1


def apply_deadzone(value):
    if abs(value) < DEADZONE:
        return 0.0

    return np.sign(value) * (
        (abs(value) - DEADZONE) / (1.0 - DEADZONE)
    )


def trigger_value(axis_value):
    value = (axis_value + 1.0) / 2.0
    return 0.0 if value < 0.08 else value


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)

    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c],
    ])


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)

    return np.array([
        [c, -s, 0],
        [s, c, 0],
        [0, 0, 1],
    ])


def orientation_error(target, actual):
    relative = target.T @ actual

    cosine = np.clip(
        (np.trace(relative) - 1.0) / 2.0,
        -1.0,
        1.0,
    )

    return np.arccos(cosine)


def get_orientation_offsets(pose, initial_pose):
    relative = pose[:3, :3] @ initial_pose[:3, :3].T

    yaw = np.arctan2(relative[1, 0], relative[0, 0])
    pitch = np.arctan2(-relative[2, 0], relative[2, 2])

    return yaw, pitch


def main():
    if not os.path.isfile(URDF):
        raise FileNotFoundError(URDF)

    kin = RobotKinematics(
        urdf_path=URDF,
        target_frame_name="gripper_frame_link",
        joint_names=JOINTS,
    )

    limits = np.array([
        np.rad2deg(kin.robot.get_joint_limits(name))
        for name in JOINTS
    ])

    config = SO101FollowerConfig(
        port=PORT,
        id=ROBOT_ID,
        use_degrees=True,

        # Rate limiting is handled below, before send_action().
        max_relative_target=None,

        disable_torque_on_disconnect=True,
    )

    robot = SO101Follower(config)

    pygame_ready = False
    pad = None

    try:
        print(f"\nConnecting to SO101 on {PORT}...")

        robot.connect(calibrate=False)

        observation = robot.get_observation()

        current_joints = np.array([
            observation[f"{joint}.pos"]
            for joint in JOINTS
        ], dtype=float)

        if not np.all(np.isfinite(current_joints)):
            raise RuntimeError("Invalid joint readings.")

        # Permit the initial pose, but do not allow further
        # movement outside the nominal URDF joint limits.
        safe_min = np.minimum(
            limits[:, 0] + 3.0,
            current_joints,
        )

        safe_max = np.maximum(
            limits[:, 1] - 3.0,
            current_joints,
        )

        initial_pose = kin.forward_kinematics(current_joints)
        target_pose = initial_pose.copy()

        yaw = 0.0
        pitch = 0.0

        print("\nCONNECTED TO SO101")
        print("Initial joints:", np.round(current_joints, 2))
        print(
            "Initial XYZ mm:",
            np.round(initial_pose[:3, 3] * 1000, 1),
        )

        pygame.init()
        pygame.joystick.init()
        pygame_ready = True

        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No DualSense detected.")

        pad = pygame.joystick.Joystick(0)
        pad.init()

        if pad.get_numaxes() < 6:
            raise RuntimeError("Expected six DualSense axes.")

        if pad.get_numbuttons() <= DEADMAN_BUTTON:
            raise RuntimeError("Expected L1 clutch button.")

        print("\nDUALSENSE → IK → SO101")
        print("Left stick: XY")
        print("L2/R2: Z")
        print("Right stick: yaw/pitch")
        print("HOLD L1: enable movement")
        print("Release L1: stop sending movement commands")
        print("Gripper: disabled")
        print(f"Joint rate limit: {MAX_JOINT_STEP} deg/update")
        print("Ctrl+C to disconnect\n")

        last_time = time.monotonic()
        last_print = 0.0

        while True:
            now = time.monotonic()

            dt = min(now - last_time, 0.05)
            last_time = now

            pygame.event.pump()

            clutch = bool(pad.get_button(DEADMAN_BUTTON))

            position_error = float("nan")
            angle_error = float("nan")
            result = "CLUTCH OFF"

            if clutch:
                left_x = apply_deadzone(pad.get_axis(0))
                left_y = apply_deadzone(pad.get_axis(1))

                l2 = trigger_value(pad.get_axis(2))
                r2 = trigger_value(pad.get_axis(5))

                velocity = np.array([
                    -left_y,
                    left_x,
                    r2 - l2,
                ]) * LINEAR_SPEED

                proposed_position = (
                    target_pose[:3, 3] + velocity * dt
                )

                offset = (
                    proposed_position - initial_pose[:3, 3]
                )

                offset = np.clip(
                    offset,
                    -MAX_OFFSET,
                    MAX_OFFSET,
                )

                right_x = apply_deadzone(pad.get_axis(3))
                right_y = apply_deadzone(pad.get_axis(4))

                proposed_yaw = np.clip(
                    yaw - right_x * ANGULAR_SPEED * dt,
                    -MAX_ANGLE,
                    MAX_ANGLE,
                )

                proposed_pitch = np.clip(
                    pitch - right_y * ANGULAR_SPEED * dt,
                    -MAX_ANGLE,
                    MAX_ANGLE,
                )

                proposed_pose = target_pose.copy()

                proposed_pose[:3, 3] = (
                    initial_pose[:3, 3] + offset
                )

                proposed_pose[:3, :3] = (
                    rotation_z(proposed_yaw)
                    @ rotation_y(proposed_pitch)
                    @ initial_pose[:3, :3]
                )

                solution = kin.inverse_kinematics(
                    current_joint_pos=current_joints,
                    desired_ee_pose=proposed_pose,
                    orientation_weight=0.1,
                    max_iters=50,
                )

                if np.all(np.isfinite(solution)):
                    actual_pose = kin.forward_kinematics(solution)

                    position_error = np.linalg.norm(
                        proposed_pose[:3, 3]
                        - actual_pose[:3, 3]
                    )

                    angle_error = orientation_error(
                        proposed_pose[:3, :3],
                        actual_pose[:3, :3],
                    )

                    within_limits = (
                        np.all(solution >= safe_min)
                        and np.all(solution <= safe_max)
                    )

                    valid = (
                        within_limits
                        and position_error < 0.005
                        and angle_error < np.deg2rad(2.0)
                    )

                    if valid:
                        # Apply our own per-update joint rate limit.
                        limited_solution = (
                            current_joints
                            + np.clip(
                                solution - current_joints,
                                -MAX_JOINT_STEP,
                                MAX_JOINT_STEP,
                            )
                        )

                        action = {
                            f"{joint}.pos": float(value)
                            for joint, value in zip(
                                JOINTS,
                                limited_solution,
                            )
                        }

                        sent_action = robot.send_action(action)

                        # Use the actual command returned by LeRobot.
                        current_joints = np.array([
                            sent_action[f"{joint}.pos"]
                            for joint in JOINTS
                        ])

                        target_pose = kin.forward_kinematics(
                            current_joints
                        )

                        yaw, pitch = get_orientation_offsets(
                            target_pose,
                            initial_pose,
                        )

                        result = "SENT"

                    else:
                        result = "REJECTED"

                else:
                    result = "INVALID IK"

            if now - last_print >= PRINT_INTERVAL:
                print(
                    f"XYZ mm: "
                    f"{np.round(target_pose[:3, 3] * 1000, 1)}"
                    f" | Yaw/Pitch: "
                    f"{np.rad2deg([yaw, pitch]).round(1)}"
                    f" | Joints: {np.round(current_joints, 1)}"
                    f" | Pos err: {position_error * 1000:.2f} mm"
                    f" | Rot err: {np.rad2deg(angle_error):.2f} deg"
                    f" | L1: {'HELD' if clutch else 'RELEASED'}"
                    f" | {result}"
                )

                last_print = now

            time.sleep(LOOP_DT)

    except KeyboardInterrupt:
        print("\nController stopped.")

    finally:
        if pad is not None:
            pad.quit()

        if pygame_ready:
            pygame.quit()

        if robot.is_connected:
            robot.disconnect()

        print("SO101 disconnected.")


if __name__ == "__main__":
    main()
