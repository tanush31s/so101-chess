import os
import numpy as np

from lerobot.model.kinematics import RobotKinematics

URDF = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--lerobot--robot-urdfs/"
    "snapshots/1b184a0e9ea822b8f8bfd1382f3ae0b28e1bfad3/"
    "so101/so101_new_calib.urdf"
)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

WEIGHTS = [0.001, 0.01, 0.1, 1.0, 10.0]
MAX_ITERS = 50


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


def main():
    if not os.path.isfile(URDF):
        raise FileNotFoundError(URDF)

    cases = [
        ("Y +25mm", [0, 0.025, 0], 0, 0),
        ("Yaw +5deg", [0, 0, 0], 5, 0),
        ("Yaw +20deg", [0, 0, 0], 20, 0),
        ("Combined", [0.010, -0.010, 0.010], 10, -10),
    ]

    print("SO101 IK ORIENTATION-WEIGHT SWEEP")
    print("Software only — no controller or motors.")
    print("Position weight: 1.0")
    print(f"Iterations: {MAX_ITERS}")
    print("Acceptance: position <2mm, orientation <2deg")

    for weight in WEIGHTS:
        kin = RobotKinematics(
            urdf_path=URDF,
            target_frame_name="gripper_frame_link",
            joint_names=JOINTS,
        )

        limits = np.array([
            np.rad2deg(kin.robot.get_joint_limits(name))
            for name in JOINTS
        ])

        initial_joints = np.zeros(5)
        initial_pose = kin.forward_kinematics(initial_joints)

        print(f"\n{'=' * 90}")
        print(f"ORIENTATION WEIGHT: {weight}")
        print(f"{'=' * 90}")

        accepted = 0

        for name, offset, yaw_deg, pitch_deg in cases:
            target = initial_pose.copy()
            target[:3, 3] += np.array(offset)

            yaw = np.deg2rad(yaw_deg)
            pitch = np.deg2rad(pitch_deg)

            target[:3, :3] = (
                rotation_z(yaw)
                @ rotation_y(pitch)
                @ initial_pose[:3, :3]
            )

            solution = kin.inverse_kinematics(
                current_joint_pos=initial_joints.copy(),
                desired_ee_pose=target,
                position_weight=1.0,
                orientation_weight=weight,
                max_iters=MAX_ITERS,
            )

            finite = np.all(np.isfinite(solution))

            if finite:
                actual = kin.forward_kinematics(solution)

                pos_err = np.linalg.norm(
                    target[:3, 3] - actual[:3, 3]
                )

                rot_err = orientation_error(
                    target[:3, :3],
                    actual[:3, :3],
                )

                within_limits = (
                    np.all(solution >= limits[:, 0] + 3.0)
                    and np.all(solution <= limits[:, 1] - 3.0)
                )

                valid = (
                    within_limits
                    and pos_err < 0.002
                    and rot_err < np.deg2rad(2.0)
                )
            else:
                pos_err = float("inf")
                rot_err = float("inf")
                within_limits = False
                valid = False

            accepted += int(valid)

            print(
                f"{name:15s} | "
                f"Joints: {np.round(solution, 2)} | "
                f"Pos: {pos_err * 1000:8.3f} mm | "
                f"Rot: {np.rad2deg(rot_err):7.3f} deg | "
                f"Limits: {'OK' if within_limits else 'FAIL':4s} | "
                f"{'ACCEPTED' if valid else 'REJECTED'}"
            )

        print(f"Accepted: {accepted}/{len(cases)}")


if __name__ == "__main__":
    main()
