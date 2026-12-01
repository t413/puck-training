import argparse, pathlib, time

RESET_HERE_BTN = "x"    # ps4-square reset in place
RESET_CENTER_BTN = "y"  # ps4-triangle reset to map center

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
