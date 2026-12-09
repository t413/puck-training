import argparse, pathlib, time, socket

RESET_HERE_BTN = "x"    # ps4-square reset in place
RESET_CENTER_BTN = "y"  # ps4-triangle reset to map center

TELEPLOT_PORT = 47269
# obs entry name -> your firmware's Teleplot keys (same order as PolicyObs)
TELEPLOT_KEYS = {
    "velocity_cmd": ["cmd_vx", "cmd_vy", "cmd_wz"],
    "height_cmd": ["cmd_height"],
    "attitude_cmd": ["cmd_pitch", "cmd_roll"],
    "projected_gravity": ["gravity_x", "gravity_y", "gravity_z"],
    "yaw_rate": ["yaw_rate"],
    "leg_dof_position": [f"leg_pos_{i}" for i in range(6)],
    "leg_dof_velocity": [f"leg_vel_{i}" for i in range(6)],
    "wheel_dof_velocity": ["wheel_vel_0", "wheel_vel_1"],
}  # "actions" is skipped, as on the robot

class Teleplot:
    def __init__(self, host: str, port: int = TELEPLOT_PORT):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, t_ms: int, keys, values, mtu: int = 1200):
        buf = ""
        for k, v in zip(keys, values):
            line = f"{k}:{t_ms}:{v:g}|g\n"
            if len(buf) + len(line) > mtu:
                self.sock.sendto(buf.encode(), self.addr)
                buf = ""
            buf += line
        if buf:
            self.sock.sendto(buf.encode(), self.addr)
def find_latest_model():
    runs_dir = pathlib.Path(__file__).parent.parent / "runs"
    if not runs_dir.is_dir(): return None
    folders = [d for d in runs_dir.iterdir() if d.is_dir()] #only folders
    latest_run = max(folders, key=lambda d: d.stat().st_birthtime)
    latest_model = max(latest_run.glob("model_*.pt"), key=lambda f: f.stat().st_mtime)
    print(f"Found latest model: {latest_run.name}/{latest_model.name}")
    return latest_model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=pathlib.Path, nargs="?")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--randomstart", action="store_true", help="Random start position")
    parser.add_argument("--terminations", action="store_true", help="Keep termination policies")
    parser.add_argument("--teleplot", nargs="?", const="127.0.0.1", metavar="HOST", help="Stream raw policy obs to Teleplot")
    args = parser.parse_args()

    args.checkpoint = args.checkpoint or find_latest_model()
    if not args.checkpoint or not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    print(f"Using checkpoint: {args.checkpoint}")

    print("importing torch...", end=" ", flush=True)
    start = time.perf_counter()
    import torch
    print(f"{time.perf_counter() - start:.2f}s")
    print("importing genesis...", end=" ", flush=True)
    start = time.perf_counter()
    import genesis as gs
    print(f"{time.perf_counter() - start:.2f}s")
    from genesis_forge.wrappers import RslRlWrapper
    from rsl_rl.runners import OnPolicyRunner
    from puck.env import PuckEnv, HEIGHT_RANGE, INITIAL_BODY_POSITION
    from puck.train import training_cfg

    if args.device == "cpu":
        torch.set_default_device("cpu")
        backend = gs.cpu #type: ignore
    else: backend = gs.gpu #type: ignore

    gs.init(backend=backend, logging_level="warning")

    base_env = PuckEnv(num_envs=1, headless=False, max_episode_length_s=None)
    env = RslRlWrapper(base_env)
    controller = None

    try:
        from genesis_forge.gamepads import Gamepad
        print("Connecting gamepad...")
        controller = Gamepad()
        if not controller.wait_for_connection(timeout=10): #wait for connection before loading the sim
            parser.error("Error: No gamepad found. Connect one and try again.")

        env.build()

        base_env.velocity_command.use_gamepad(
            controller,
            lin_vel_x_axis=1, #l pitch
            lin_vel_y_axis=5, #throwaway
            ang_vel_z_axis=0, #l roll
        )
        base_env.attitude_command.use_gamepad(controller, pitch_axis=3, roll_axis=2)
        # map axes 4 / 5, the rocker buttons, to ramp the height command up and down
        lo, hi = HEIGHT_RANGE
        height = torch.zeros_like(base_env.height_command.command)
        height.fill_((lo + hi) / 2)
        def get_height(_ids) -> torch.Tensor:
            downv = controller.axis(4) / 2
            upv = controller.axis(5) / 2
            if abs((delta := upv - downv)) >= 0.1:
                height.add_(delta * 0.01)
            return height.clamp_(lo, hi)
        base_env.height_command.use_external_controller(get_height) #type: ignore
        controller.buttons()

        # Load trained policy
        print(f"Loading {args.checkpoint}...")
        runner = OnPolicyRunner(
            env,
            training_cfg(),
            str(args.checkpoint.parent),
            device=gs.device, #type: ignore
        )
        runner.load(str(args.checkpoint))
        policy = runner.get_inference_policy(device=gs.device) #type: ignore

        obs, _ = env.reset()

        tp = None
        if args.teleplot:
            tp = Teleplot(args.teleplot)
            layout = next(m for m in base_env.managers["observation"] if m.name == "policy").get_deployment_layout()
            frame_size = sum(e["size"] for e in layout["entries"])
            tp_entries, tp_keys, off = [], [], 0
            for e in layout["entries"]:
                keys = TELEPLOT_KEYS.get(e["name"])
                if keys:
                    assert len(keys) == e["size"], f"{e['name']}: {len(keys)} keys vs size {e['size']}"
                    tp_entries.append((off, e["size"], torch.as_tensor(e["scale"], dtype=torch.float32, device=gs.device)))
                    tp_keys += keys
                off += e["size"]
            print(f"Teleplot -> {args.teleplot}:{TELEPLOT_PORT} ({len(tp_keys)} series)")

        for cmd in [base_env.velocity_command, base_env.height_command, base_env.attitude_command]:
            cmd.resample_time_sec = None
        base_env.termination_manager.enabled = args.terminations

        def do_reset(in_place: bool):
            xy = base_env.robot.get_pos()[0, :2].clone() #type: ignore
            env.reset()  # on_reset randomizes position, so we override it below
            if in_place:
                z = base_env.terrain_manager.get_terrain_height(xy[0:1], xy[1:2]) + INITIAL_BODY_POSITION[2]
                pos = torch.cat([xy, z]).unsqueeze(0)
            else:
                layout = base_env.terrain_layout
                sub_w, sub_h = layout.subterrain_size
                pos = torch.tensor((len(layout.grid[0]) * sub_w / 2.0, len(layout.grid) * sub_h / 2.0, 0.5), dtype=torch.float32, device=gs.device).repeat(1, 1)
            base_env.robot.set_pos(pos) #type: ignore
            return env.get_observations()

        if not args.randomstart:  # center robot instead
            do_reset(False)

        print("Puck is live! Ctrl-C to quit.")

        prev_buttons = set()
        with torch.inference_mode():
            while True:
                pressed = set(controller.buttons())
                new = pressed - prev_buttons
                prev_buttons = pressed
                if RESET_CENTER_BTN in new: obs = do_reset(in_place=False)
                elif RESET_HERE_BTN in new: obs = do_reset(in_place=True)
                elif new: print(f"Pressed buttons: {new}")
                actions = policy(obs)
                obs, _rews, _dones, _infos = env.step(actions)
                if tp:
                    pobs = obs["policy"] if hasattr(obs, "keys") else obs
                    frame = pobs[0, :frame_size]  # newest frame first
                    vals = torch.cat([frame[o:o + n] / s for o, n, s in tp_entries]).tolist()
                    tp.send(int(base_env.step_count * base_env.dt * 1000), tp_keys, vals)
    except KeyboardInterrupt:
        pass
    except gs.GenesisException as e:
        if str(e) != "Viewer closed.":
            raise
    finally:
        if controller is not None:
            controller.stop()
        env.close()


if __name__ == "__main__":
    main()
