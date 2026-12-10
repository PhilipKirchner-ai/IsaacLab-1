# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg, ObservationTermCfg, ObservationGroupCfg

from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, RewardsCfg

##
# Pre-defined configs
##
from isaaclab_assets.robots.bd import BD_CFG  # isort: skip
from isaaclab_assets.robots.bd import BD_IMU_CFG # isort: skip
from isaaclab.sensors import ImuCfg
from . import bd_rewards


@configclass
class BdRewardsCfg(RewardsCfg):
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-20.0)
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=50.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*Foot_Pitch_link"]),
            "command_name": "base_velocity",
            "threshold": 0.3,
        },
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*Hip_Roll_joint", ".*Hip_Yaw_joint", ".*Hip_Pitch_joint"])},
    )
    joint_deviation_knee = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-4.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*Knee_Pitch_joint"])},
    )
    joint_vel_l1_head = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*Neck_Pitch_joint", "Head_Yaw_joint"])},
    )
    joint_deviation_head = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*Neck_Pitch_joint", "Head_Yaw_joint"])},
    )

    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*Knee_Pitch_joint", ".*Hip_Pitch_joint", ".*Foot_Pitch_joint"])},
    )
    hip_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*Hip_Yaw_joint", ".*Hip_Roll_joint"])},
    )
    head_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["Head_Yaw_joint", ".*Neck_Pitch_joint"])},
    )

    # FIXED: flat_orientation_l2 returns a positive penalty value, so the weight MUST be negative.
    # It was +15.0 before, which rewarded the robot for tilting (torso/head hanging down).
    root_orientation = RewTerm(
        func=mdp.flat_orientation_l2,
        weight=-15.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # NEW: penalize head tilt separately
    head_orientation = RewTerm(
        func=bd_rewards.link_flat_orientation_l2,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["Head_Yaw_link"])},
    )
    # OPTIONAL: uncomment after you measured the real standing height of base_link (flat terrain only)
    # root_height = RewTerm(
    #     func=mdp.root_height_l2,
    #     weight=-10.0,
    #     params={"target_height": 0.9, "asset_cfg": SceneEntityCfg("robot")},  # <-- 0.9 is a placeholder!
    # )

    stillness_penalty = RewTerm(
        func=mdp.penalize_stillness,
        weight=-20.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class BdRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Bd rough environment configuration."""

    rewards: BdRewardsCfg = BdRewardsCfg()

    @configclass
    class ObservationsCfg:
        """Observation specifications for the MDP."""

        @configclass
        class PolicyCfg(ObservationGroupCfg):
            """Observations for policy group."""

            # Base observations - THESE ARE REQUIRED
            base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
            base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel)
            projected_gravity = ObservationTermCfg(func=mdp.projected_gravity)
            velocity_commands = ObservationTermCfg(
                func=mdp.generated_commands,
                params={"command_name": "base_velocity"}
            )
            joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel)
            joint_vel = ObservationTermCfg(func=mdp.joint_vel_rel)
            actions = ObservationTermCfg(func=mdp.last_action)

            # Your IMU observations - ADD AFTER the base observations
            imu_ang_vel = ObservationTermCfg(
                func=mdp.imu_ang_vel,
                params={"asset_cfg": SceneEntityCfg("imu_sensor")},
            )

            imu_lin_acc = ObservationTermCfg(
                func=mdp.imu_lin_acc,
                params={"asset_cfg": SceneEntityCfg("imu_sensor")},
            )

            def __post_init__(self):
                self.enable_corruption = True
                self.concatenate_terms = True

        # Assign the policy group
        policy: PolicyCfg = PolicyCfg()

    # Override the observations with your custom configuration
    observations: ObservationsCfg = ObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # scene
        self.scene.robot = BD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base_link"

        # Add IMU sensor to scene - use BD_IMU_CFG which you imported
        self.scene.imu_sensor = BD_IMU_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot/base_link")

        # actions
        self.actions.joint_pos.scale = 0.8

        # events
        self.events.push_robot = None
        self.events.add_base_mass = None
        self.events.reset_robot_joints.params["position_range"] = (0.8, 0.8)
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ["base_link"]
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }

        # terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = ["base_link", "Head_Yaw_link", ".*Knee_Pitch_link", ".*Hip_Roll_link"]

        # rewards
        self.rewards.undesired_contacts = None
        self.rewards.dof_torques_l2.weight = -5.0e-6
        self.rewards.track_lin_vel_xy_exp.weight = 200.0
        self.rewards.track_ang_vel_z_exp.weight = 100.0
        self.rewards.action_rate_l2.weight *= 1.5
        self.rewards.dof_acc_l2.weight *= 1.5


@configclass
class BdRoughEnvCfg_PLAY(BdRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.commands.base_velocity.ranges.lin_vel_x = (-1.2, 1.2)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.2, 1.2)
        self.commands.base_velocity.ranges.heading = (-3.14, 3.14)
        # disable randomization for play
        self.observations.policy.enable_corruption = False