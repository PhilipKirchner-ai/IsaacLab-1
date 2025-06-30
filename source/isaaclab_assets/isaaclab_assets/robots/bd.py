# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for a simple Bd robot."""


import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.actuators import DelayedPDActuatorCfg

##
# Configuration
##

BD_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"C:/IsaacLab/BD_Files/robot/robot.usd",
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
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 2.0), joint_pos={
            "LH_Z_HR": 0.0,
            "RH_Z_HR": 0.0,
            "N_X_NE": 0.0,
            "H_X_NE": 0.0,
            "LH_X_HFE": 0.0,
            "RH_X_HFE": 0.0,
            "LUL_Y_HAA": 0.0,
            "RUL_Y_HAA": 0.0,
            "H_Z_NE": 0.0,
            "LLL_X_KFE": 0.0,
            "RLL_X_KFE": 0.0,
            "LF_X_FFE": 0.0,
            "RF_X_FFE": 0.0
            }
    ),
    actuators={
        "hr": DelayedPDActuatorCfg(
            joint_names_expr=[".*HR"],
            effort_limit=4.0,
            velocity_limit=5.817,
            stiffness=10.0,
            damping=1.5,
            armature=6.9e-5 * 81,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
        "ne": DelayedPDActuatorCfg(
            joint_names_expr=[".*NE"],
            effort_limit=1.0,
            velocity_limit=5.2360,
            stiffness=10.0,
            damping=1.5,
            armature=6.9e-5 * 81,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
        "hfe": DelayedPDActuatorCfg(
            joint_names_expr=[".*HFE"],
            effort_limit=4.0,
            velocity_limit=5.817,
            stiffness=10.0,
            damping=1.5,
            armature=6.9e-5 * 81,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
        "haa": DelayedPDActuatorCfg(
            joint_names_expr=[".*HAA"],
            effort_limit=1.9,
            velocity_limit=5.7080,
            stiffness=10.0,
            damping=1.5,
            armature=6.9e-5 * 81,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
        "kfe": DelayedPDActuatorCfg(
            joint_names_expr=[".*KFE"],
            effort_limit=8.0,
            velocity_limit=2.9115,
            stiffness=10.0,
            damping=1.5,
            armature=6.9e-5 * 81,
            friction=0.05,
            min_delay=0,
            max_delay=4,
        ),
        "ffe": DelayedPDActuatorCfg(
            joint_names_expr=[".*FFE"],
            effort_limit=1.9,
            velocity_limit=5.7080,
            stiffness=10.0,
            damping=1.5,
            armature=6.9e-5 * 81,
            friction=0.02,
            min_delay=0,
            max_delay=4,
        ),
    },
    soft_joint_pos_limit_factor=0.95,
)