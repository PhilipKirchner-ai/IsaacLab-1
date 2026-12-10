# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from .rough_env_cfg import BdRoughEnvCfg


@configclass
class BdFlatEnvCfg(BdRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # rewards
        # root_orientation (-15) in BdRewardsCfg already does this job, so disable the duplicate
        self.rewards.flat_orientation_l2 = None
        self.rewards.feet_air_time.weight = 75.0
        self.rewards.joint_deviation_hip.params["asset_cfg"].joint_names = ["Right_Hip_Yaw_joint", "Left_Hip_Yaw_joint", "Right_Hip_Roll_joint", "Left_Hip_Roll_joint"]
        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        # no height scan
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None


class BdFlatEnvCfg_PLAY(BdFlatEnvCfg):
    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False