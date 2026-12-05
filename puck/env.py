import math, torch, typing, collections.abc
import genesis as gs
from genesis_forge import ManagedEnvironment, terrain
import genesis_forge.managers as gf_mgrs
import genesis_forge.managers.actuator as gf_mgrs_a
import genesis_forge.mdp as gf_mdp
from genesis.utils import geom as gs_util_geom

CONTROL_DT = 1 / 50
INITIAL_BODY_POSITION = (0.0, 0.0, 0.231) #initial robot height in standing pose
HEIGHT_RANGE = (0.02, 0.32) # (m)
MAX_YAW_RATE = 3.0 # (rad/s)
PITCH_RANGE = (math.radians(-30), math.radians(30))
ROLL_RANGE = (math.radians(-50), math.radians(50))
STANDING_JOINT_POSITIONS = {
    "flexor_r": 0.0,
    "hip_r": math.pi / 4,
    "hip_l": -math.pi / 4,
    "knee_r": math.pi / 2,
    "knee_l": -math.pi / 2,
    "flexor_l": 0.0,
}
GATE_STEP = 800 * 24

class SaturatingVelocityActionManager(gf_mgrs.VelocityActionManager):
    @typing.override
    def __init__(self, env, no_load: gf_mgrs_a.NoisyValue, **kw):
        super().__init__(env, **kw)
        self._nl = no_load # NoisyValue(value, noise) -> uniform value±noise
    @typing.override
    def build(self):
        super().build()
        self.no_load = torch.full((self.env.num_envs, self.num_dofs), self._nl.value, device=gs.device)
    @typing.override
    def reset(self, envs_idx=None):
        super().reset(envs_idx)
        idx = self.env.all_envs_idx if envs_idx is None else envs_idx
        lo, hi = self._nl.value - self._nl.noise, self._nl.value + self._nl.noise
        # one draw per env (both wheels share a battery); use (len(idx), self.num_dofs) for per-wheel
        self.no_load[idx] = torch.empty(len(idx), 1, device=gs.device).uniform_(lo, hi)
    @typing.override
    def process_actions(self, actions):
        t = super().process_actions(actions)
        return torch.maximum(torch.minimum(t, self.no_load), -self.no_load)
    # base_frac = 0.6   # fraction of no-load speed where torque starts fading (0 = linear from zero speed)
    # @typing.override
    # def send_actions_to_simulation(self, actions):
    #     am = self.actuator_manager
    #     vel = self.get_dofs_velocity()
    #     tau_max = am.get_dofs_max_force()                       # (n_envs, n_dofs), includes your NoisyValue(12, 2)
    #     fade = ((1 - vel.abs() / self.no_load) / (1 - self.base_frac)).clamp(0, 1)
    #     avail = tau_max * fade                                  # motoring-direction torque left at this speed
    #     fwd = vel >= 0
    #     upper = torch.where(fwd, avail, tau_max)                # braking direction keeps full torque
    #     lower = -torch.where(fwd, tau_max, avail)
    #     am._robot.set_dofs_force_range(lower, upper, self._dofs_idx_tensor)   # private attr, same call ActuatorManager.reset uses
    #     am.control_dofs_velocity(actions, self._dofs_idx_tensor)

class PuckEnv(ManagedEnvironment):
    def __init__(
        self,
        num_envs: int = 1,
        dt: float = CONTROL_DT,
        max_episode_length_s: int | None = 20,
        headless: bool = True,
    ):
        super().__init__(
            num_envs=num_envs,
            dt=dt,
            max_episode_length_sec=max_episode_length_s,
            max_episode_random_scaling=0.1,
        )
        self.scene = gs.Scene(
            show_viewer=not headless,
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=4),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(-1.5, -1.0, 0.8),
                camera_lookat=(0.0, 0.0, 0.2),
                camera_fov=33,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(1))),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
                max_collision_pairs=30,
                batch_links_info=True, #required for mass randomization
                batch_dofs_info=True,
            ),
        )
        bdr = 0.1 if num_envs == 1 else 1.0 #sharp sim changes are good torture tests for sim driving
        self.terrain_layout = terrain.TerrainLayout(
            self.scene,
            subterrain_size=(24, 24),
            horizontal_scale=0.1,
            grid=[
                [ terrain.Flat(), terrain.Wave(num_waves=10, border_width=bdr, amplitude=0.1) ], #flat, wavy
                [ terrain.Wave(num_waves=100, amplitude=0.02, border_width=bdr), terrain.Wave(num_waves=2, amplitude=0.3, border_width=bdr) ], # rough, big wide gradient waves
            ],
        )
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(
                file="robot.xml",
                pos=INITIAL_BODY_POSITION,
                quat=(1.0, 0.0, 0.0, 0.0),
            ),
        )
        self.imu = self.scene.add_sensor( # type: ignore
            imu_sensor := gs.sensors.IMU(
                entity_idx=self.robot.idx,
                link_idx_local=self.robot.get_link("body").idx_local,
                pos_offset=(0, 0, 0.14),
                acc_noise=(0.01,) * 3, gyro_noise=(0.01,) * 3,
                # acc_random_walk=(0.001,) * 3, gyro_random_walk=(0.001,) * 3,
                # delay=self.dt * 0.5, jitter=self.dt * 0.5,
                # draw_debug=True,
            )
        )
        self.imu_sensor = imu_sensor
        if self.scene.viewer is not None:
            self.scene.viewer.follow_entity(self.robot)
        self.camera = self.scene.add_camera( # type: ignore
            pos=(-1.5, -1.0, 0.8),
            lookat=(0.0, 0.0, 0.2),
            res=(640, 480),
            fov=20,
            env_idx=0,
            debug=True,
        )
        self.camera.follow_entity(self.robot)

    def config(self):
        self.terrain_manager = gf_mgrs.TerrainManager(self, layout=self.terrain_layout)
        BODY_MASS = float(self.robot.get_link("body").get_mass().mean().item())
        print(f"Body mass: {BODY_MASS}")
        self.robot_manager = gf_mgrs.EntityManager(
            self,
            entity=self.robot,
            on_reset={
                "position": {
                    "fn": gf_mdp.reset.randomize_terrain_position(
                        terrain_manager=self.terrain_manager,
                        height_offset=INITIAL_BODY_POSITION[2],
                    ),
                },
                "body_mass": {
                    "fn": gf_mdp.reset.randomize_link_mass_shift(
                        link_name="body",
                        mass_range=(-BODY_MASS * 0.1, BODY_MASS * 0.3),
                        min_step_count_between_reset=10,
                    ),
                },
                "leg_mass": {
                    "fn": gf_mdp.reset.randomize_link_mass_shift(
                        link_name=["flexor_.*", "hamstring_.*", "shin_.*", "wheel_.*"],
                        mass_range=(-0.01, 0.08),
                        min_step_count_between_reset=10,
                    ),
                },
            },
        )

        self.leg_actuators = gf_mgrs.ActuatorManager(
            self,
            joint_names=["flexor_.*", "hip_.*", "knee_.*"],
            default_pos={
                joint_name: gf_mgrs_a.NoisyValue(value, 0.02)
                for joint_name, value in STANDING_JOINT_POSITIONS.items()
            },
            kp=gf_mgrs_a.NoisyValue(10, 2.0),  # +/- 1.0
            kv=gf_mgrs_a.NoisyValue(0.5, 0.1),  # +/- 0.05
            damping=gf_mgrs_a.NoisyValue(0.5, 0.05),  # +/- 0.05
            frictionloss=gf_mgrs_a.NoisyValue(0.1, 0.01),  # +/- 0.01
            armature=gf_mgrs_a.NoisyValue(0.01, 0.001),  # +/- 0.001
            max_force={
                "flexor_.*": gf_mgrs_a.NoisyValue(6.0, 0.6),
                "hip_.*": gf_mgrs_a.NoisyValue(6.0, 0.6),
                "knee_.*": gf_mgrs_a.NoisyValue(12.0, 1.2),
            },
        )
        self.leg_actions = gf_mgrs.PositionActionManager(
            self,
            scale={
                "knee_.*": 0.5, #knees get largest range to encourage crouching behavior
                "hip_.*": 0.25,
                "flexor_.*": 0.25,
            },
            use_default_offset=True,
            actuator_manager=self.leg_actuators,
            delay_step=(0, 2),
        )

        self.wheel_actuators = gf_mgrs.ActuatorManager(
            self,
            joint_names=["wheel_.*"],
            default_pos=0.0,
            max_force=gf_mgrs_a.NoisyValue(12.0, 2.0), #cybergear max torque
            kv=gf_mgrs_a.NoisyValue(0.5, 0.1),  # +/- 0.05
            damping=gf_mgrs_a.NoisyValue(0.1, 0.1),
            frictionloss=gf_mgrs_a.NoisyValue(0.1, 0.02),  # +/- 0.01
            armature=gf_mgrs_a.NoisyValue(0.01, 0.001),  # +/- 0.001
        )
        self.wheel_actions = SaturatingVelocityActionManager(
            self,
            no_load=gf_mgrs_a.NoisyValue(28.0, 1.0),
            scale=5.0, #needs to explore more movement to get balancing
            clip=(-50,50), #actual max is ~30rad/s
            actuator_manager=self.wheel_actuators,
            delay_step=(0, 2),
        )

        self.velocity_command = gf_mgrs.VelocityCommandManager(
            self,
            range={
                "lin_vel_x": (-2.0, 2.0),
                "lin_vel_y": (0.0, 0.0),
                "ang_vel_z": (-MAX_YAW_RATE, MAX_YAW_RATE),
            },
            stopped_probability=0.2,
            resample_time_sec=5.0,
            debug_visualizer=True,
            debug_visualizer_cfg={ "envs_idx": [0], "arrow_offset": 0.2 },
        )

        self.height_command = gf_mgrs.CommandManager(
            self,
            range=HEIGHT_RANGE,
            resample_time_sec=4.0,
        )
        self.attitude_command = gf_mgrs.AttitudeCommandManager(
            self,
            range={ "pitch": PITCH_RANGE, "roll": ROLL_RANGE },
            level_probability=0.2,  # 20% chance of a level command
        )

        def square_linear_error(error: torch.Tensor, scale: float) -> torch.Tensor:
            '''exponential reward with additial linear penalty to provide gradient pressure for large errors'''
            return torch.exp(-(error / scale).square()) - 0.1 * (error.abs() / scale)

        def hip_flexor_alignment(env) -> torch.Tensor:
            joint_positions = self.leg_actuators.get_dofs_position()
            flexor_indices = [ self.leg_actuators.dofs_names.index(name) for name in ("flexor_r", "flexor_l") ]
            max_flexor_angle = joint_positions[:, flexor_indices].abs().amax(dim=1)
            tolerance = math.pi / 15 #12deg
            excess = torch.relu(max_flexor_angle - tolerance)
            return square_linear_error(-4.0 * excess, tolerance)
        def hip_knee_symmetry(env) -> torch.Tensor:
            '''Punish asymmetry between mirrored hip & knee joints.'''
            positions = self.leg_actuators.get_dofs_position()
            dof_indices = { name: index for index, name in enumerate(self.leg_actuators.dofs_names) }
            mirrored_joints = (
                ("hip_l", "hip_r", -1.0),
                ("knee_l", "knee_r", -1.0),
            )
            errors = torch.stack(
                [ positions[:, dof_indices[left]] - sign * positions[:, dof_indices[right]] for left, right, sign in mirrored_joints ],
                dim=1,
            )
            symmetry_reward = torch.exp(-errors.square().mean(dim=1))
            near_zero_roll = self.attitude_command.command[:, 0].abs() < math.radians(5)
            return symmetry_reward * near_zero_roll.to(symmetry_reward.dtype)

        self.reward_mgr = gf_mgrs.RewardManager(
            self,
            logging_enabled=True,
            cfg={
                "command_linear_velocity": {
                    "weight": 3.0,
                    "fn": gf_mdp.rewards.command_tracking_lin_vel(
                        vel_cmd_manager=self.velocity_command,
                        entity_manager=self.robot_manager,
                    ),
                },
                "command_angular_velocity": {
                    "weight": 1.0,
                    "fn": gf_mdp.rewards.command_tracking_ang_vel(
                        vel_cmd_manager=self.velocity_command,
                        entity_manager=self.robot_manager,
                    ),
                },
                "command_height": {
                    "weight": 1.6,
                    "fn": gf_mdp.rewards.base_height_exp(
                        height_command=self.height_command,
                        entity_manager=self.robot_manager,
                        terrain_manager=self.terrain_manager,
                        sensitivity=0.005,
                    ),
                },
                "tracking_attitude": {
                    "weight": 1.0,
                    "fn": gf_mdp.rewards.command_tracking_attitude(
                        attitude_command=self.attitude_command,
                        entity_manager=self.robot_manager,
                    ),
                },
                "hip_flexor_alignment": { "weight": -0.1, "fn": hip_flexor_alignment },
                "leg_symmetry":         { "weight": -0.1, "fn": hip_knee_symmetry },
                # Reduce large rates of change -- encourage smoother movements/actions
                "leg_action_rate": {
                    "weight": -0.01,
                    "fn": gf_mdp.rewards.action_rate_l2(action_manager=self.leg_actions),
                },
                "wheel_action_rate": {
                    "weight": -0.01,
                    "fn": gf_mdp.rewards.action_rate_l2(action_manager=self.wheel_actions),
                },
                # Reduce joint jitters and encourage smooth actions
                "leg_joint_jitter": {
                    "weight": -0.05,
                    "fn": gf_mdp.rewards.action_acceleration_l2(
                        action_manager=self.leg_actions
                    ),
                },
            },
        )

        # Terminate when anything but wheels touch ground, otherwise it won't learn to balance
        self.ground_contact = gf_mgrs.ContactManager(
            self,
            entity=self.robot,
            link_names=["body", "flexor.*", "hamstring.*", "shin.*"],
            with_entity=self.terrain,
        )

        self.termination_manager = gf_mgrs.TerminationManager(
            self,
            logging_enabled=True,
            term_cfg={
                "timeout": {
                    "fn": gf_mdp.terminations.timeout(),
                    "time_out": True,
                },
                "ground_contact": {
                    "fn": gf_mdp.terminations.contact_force(
                        contact_manager=self.ground_contact,
                        threshold=1.0,
                    ),
                },
                "out_of_bounds": {
                    "time_out": True,
                    "fn": gf_mdp.terminations.out_of_bounds(
                        terrain_manager=self.terrain_manager,
                    ),
                },
            },
        )

        self.observation_manager = gf_mgrs.ObservationManager(
            self,
            name="policy",
            history_len=3,
            cfg={
                "velocity_cmd": {"fn": self.velocity_command.observation},
                "height_cmd": {"fn": self.height_command.observation},
                "attitude_cmd": {"fn": self.attitude_command.observation},
                "imu_projected_gravity": { "fn": gf_mdp.observations.imu_projected_gravity(imu_sensor=self.imu) },
                "yaw_rate": { "fn": lambda env: self.imu.read().ang_vel[:, 2:3], "clip": (-35.0, 35.0) }, # rad/s, yaw only
                # "gyro" : { "fn": lambda env: self.imu.read().ang_vel,        "clip": (-35.0, 35.0) }, #unscaled, in rad/s
                # "accel": { "fn": lambda env: self.imu.read().lin_acc / 9.81, "clip": ( -8.0,  8.0) }, #scaled to 1g
                "leg_dof_position": {
                    "fn": lambda env: self.leg_actions.get_dofs_position(),
                    "noise": 0.02,
                },
                "leg_dof_velocity": {
                    "fn": lambda env: self.leg_actions.get_dofs_velocity(),
                    "scale": 0.05,
                    "clip": (-100.0, 100.0),
                    "noise": 0.02,
                },
                "wheel_dof_velocity": {
                    "fn": lambda env: self.wheel_actions.get_dofs_velocity(),
                    "scale": 0.05,
                    "clip": (-100.0, 100.0),
                    "noise": 0.02,
                },
                "actions": {
                    "fn": gf_mdp.observations.current_actions(),
                },
            },
        )

        # Privileged observations for the PPO critic, which the robot cannot measure directly
        gf_mgrs.ObservationManager(
            self,
            name="privileged",
            cfg={
                "linear_velocity": {
                    "fn": lambda env: self.robot_manager.get_linear_velocity(),
                    "clip": (-100.0, 100.0),
                },
                # "projected_gravity": { "fn": lambda env: self.robot_manager.get_projected_gravity() },
                # "angular_velocity":  { "fn": lambda env: self.robot_manager.get_angular_velocity() },
                "base_height": {
                    "fn": lambda env: self.robot_manager.base_pos[:, 2:3],
                },
            },
        )


    @typing.override
    def reset(self, env_ids: torch.Tensor | collections.abc.Sequence[int] | None = None):
        out = super().reset(env_ids)

        if self.step_count > GATE_STEP and self.imu_sensor.delay == 0:
            self.imu_sensor.delay = self.dt
            self.imu_sensor.jitter = self.dt
            self.imu_sensor.acc_random_walk=(0.001,) * 3
            self.imu_sensor.gyro_random_walk=(0.001,) * 3
            print(f"IMU sensor delay+jitter now set to {self.imu_sensor.delay}")

        return out


    # @typing.override
    # def step(self, actions):
    #     result = super().step(actions)
    #     if self.num_envs == 1:
    #         obs, _, _, _, _ = result
    #         print("Policy observation:", obs[0].detach().cpu().numpy())
    #     return result

    # @typing.override
    # def get_observations(self):
    #     obs = super().get_observations()

    #     if self.num_envs == 1:
    #         values = self.extras["observations"]["policy"][0]
    #         values = values.detach().cpu().numpy()

    #         layout = self.observation_manager.get_deployment_layout()
    #         entries = layout["entries"]
    #         frame_size = sum(e["size"] for e in entries)
    #         history = layout["history_length"]

    #         for h in range(history):
    #             print(f"\nH{h} ", end="")
    #             offset = h * frame_size

    #             for e in entries:
    #                 n = e["size"]
    #                 v = values[offset:offset + n]
    #                 print(f"{e['name']:<12}[{ ' '.join(f'{x:+.3f}' for x in v) }]", end=" ")
    #                 offset += n

    #             print()

    #     return obs
