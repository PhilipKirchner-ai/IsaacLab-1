# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for a simple Bd robot."""


from isaaclab.sensors.imu.imu_cfg import ImuCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.utils.configclass import configclass

##
# Configuration
##



BD_IMU_CFG = ImuCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base_link",
    update_period=0.01,
    debug_vis=False
)

BD_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"C:/IsaacLab/BD_SimData/robot/robot.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
    ),

    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.28), joint_pos={
            "Left_Hip_Yaw_joint": 0.0,
            "Right_Hip_Yaw_joint": 0.0,
            "Left_Hip_Pitch_joint": 0.6109,        # 35°
            "Right_Hip_Pitch_joint": 0.6109,       # 35°
            "Left_Hip_Roll_joint": 0.0,
            "Right_Hip_Roll_joint": 0.0,
            "Left_Knee_Pitch_joint": -1.0472,      # -60°
            "Right_Knee_Pitch_joint": -1.0472,     # -60°
            "Left_Foot_Pitch_joint": 0.4363,       # 25°
            "Right_Foot_Pitch_joint": 0.4363,      # 25°
            "Lower_Neck_Pitch_joint": 0.6109,      # 35°
            "Upper_Neck_Pitch_joint": 0.6109,      # 35°
            "Head_Yaw_joint": 0.0,
        }
    ),
    actuators={
        "Hip_Yaw_joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*Hip_Yaw_joint"],
            effort_limit=3.9227,
            velocity_limit=5.817,
            stiffness=10.0,
            damping=1.5,
            armature=6e-5,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
        "Hip_Pitch_joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*Hip_Pitch_joint"],
            effort_limit=3.9227,
            velocity_limit=5.817,
            stiffness=10.0,
            damping=1.5,
            armature=6e-5,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
        "Hip_Roll_joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*Hip_Roll_joint"],
            effort_limit=1.911,
            velocity_limit=5.0,
            stiffness=10.0,
            damping=1.0,
            armature=2.2e-5,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
        "Knee_Pitch_joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*Knee_Pitch_joint"],
            effort_limit=1.96135,
            velocity_limit=2.908,
            stiffness=20.0,
            damping=2.0,
            armature=6e-5,
            friction=0.05,
            min_delay=0,
            max_delay=8,
        ),
        "Foot_Pitch_joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*Foot_Pitch_joint"],
            effort_limit=0.1765,
            velocity_limit=10.472,
            stiffness=6.0,
            damping=1.0,
            armature=4e-4,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
        "Neck_Pitch_joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*Neck_Pitch_joint"],
            effort_limit=0.1765,
            velocity_limit=10.472,
            stiffness=6.0,
            damping=1.0,
            armature=4e-4,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
        "Head_Yaw_joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*Head_Yaw_joint"],
            effort_limit=0.1765,
            velocity_limit=10.472,
            stiffness=6.0,
            damping=1.0,
            armature=4e-4,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
    },
    soft_joint_pos_limit_factor=0.95,
)