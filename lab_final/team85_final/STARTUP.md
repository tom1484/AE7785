# Startup: one command per run

Run from `~/Workspace/turtlebot3_ws` in zsh with `conda activate humble`, robot bringup
already running. One command starts Nav2, the sign detector, the mission and RViz, then
everything runs by itself:

1. AMCL pose = center of the `start:=` cell, facing the given heading.
2. ICP of the LIDAR onto the saved map corrects that pose (rejected if < 80 % of points on
   walls or the correction is > 35 cm / 35 deg).
3. 360 deg spin in place so AMCL converges, then `/localization_ready`.
4. The mission starts on its own: drives the signs to the goal, beeps, stops.

The fast Nav2 profile is the default (`fast:=false` for the base one).

`start:=row,col,heading`: the cell the robot stands in and the way it faces, heading
E/N/W/S. Row = +y, col = +x of `config/maze.yaml`; cells (0,0) to (2,5).

## Real robot

```zsh
# Sighting-only graph (fastest: reads signs while driving, one close read at the goal)
src/team85_final/scripts/launch/final.zsh planner:=graph start:=0,5,N planner_params:="{inspect: false}"

# Graph planner with inspections (stops at each wall to read; the reliable mode)
src/team85_final/scripts/launch/final.zsh planner:=graph start:=0,5,N

# Grid planner (simple: drive to a wall, read, obey)
src/team85_final/scripts/launch/final.zsh planner:=grid start:=0,5,N

# Any of the above with the base (slower) Nav2 profile
src/team85_final/scripts/launch/final.zsh planner:=graph start:=0,5,N fast:=false
```

### Add-ons (any mode)

| Argument | Effect |
|---|---|
| `graph_dump:=runs/<date>/graph.yaml` | save the sign graph at the end (for `plot_graph`) |
| `rviz:=false` | no RViz window |
| `spin:=false` | skip the 360 deg spin |
| `refine_pose:=false` | skip the ICP correction |
| `mission:=false` | Nav2 + detector only, no mission (e.g. for `calib_camera`) |

## Simulation (Gazebo)

No `start:=`: the robot spawns at (0,0)E (`spawn` in `config/maze_sim.yaml`) and the initial
pose is set from there.

```zsh
src/team85_final/scripts/launch/final.zsh --sim planner:=graph planner_params:="{inspect: false}"
src/team85_final/scripts/launch/final.zsh --sim planner:=graph gui:=false   # no Gazebo window
```

After a sim run: `pkill -9 -f gzserver` (Gazebo ignores Ctrl-C).

## Onboard (robot's Pi; headless proof, not the demo plan)

```zsh
ssh turtlebot
~/final_ws/src/team85_final/scripts/onboard.sh planner:=graph start:=0,5,N \
    detector_model:=$HOME/final_ws/signs_256_all.onnx detector_imgsz:=256 \
    planner_params:="{inspect: false}"
```

Onboard keeps the base Nav2 profile unless `fast:=true` (never tested on the Pi).

## Before a real run

- Bringup running on the robot (`ssh turtlebot`, tmux session 0).
- `/scan` and `/odom` actually publish (not just in the node list).
- Wheels don't move? `/sensor_state` probably shows `torque: false`:
  `ros2 service call /motor_power std_srvs/srv/SetBool "{data: true}"`.
- Robot at the given cell, heading roughly right (> 35 deg off -> ICP rejects the correction).
