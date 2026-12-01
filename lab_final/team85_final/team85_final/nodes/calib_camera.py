"""
calib_camera: measure the camera's mount yaw from sign detections (maze/camera_calib.py).

Stand the robot at a cell center with Nav2/AMCL localized and the sign detector running
(e.g. `final.zsh start:=r,c,h mission:=false`). The node turns in place in --step degree
steps (one full turn per cell), dwells at each stop and records every detection taken
while the robot stands still, with the map-frame pose at the image stamp. Repeat at a few
cells (--append to the same file); then it fits the yaw against the known signs.

    calib_camera --out runs/calib.yaml [--append] [--step 30] [--dwell 2.5]
    calib_camera --fit runs/calib.yaml --signs runs/2026-11-23_real/graph_explore.yaml

Result: `delta` (+ = camera turned left). The mission's ray placement uses
camera_yaw_offset = delta (config/final.yaml). Ctrl-C stops the robot.
"""

import argparse
import math
import sys
from pathlib import Path

import yaml

from ..maze.camera_calib import Sample, assign_faces, fit_delta
from ..maze.geometry import Cell, CellPose, Heading
from ..maze.grid import MazeGrid
from ..vision.signs import SignClass


def norm_label(name: str) -> str:
    return SignClass.from_name(name).name


def load_signs(path: str) -> dict[CellPose, str]:
    """Faces -> sign from a graph dump (mission graph_dump / plot_graph input)."""
    d = yaml.safe_load(Path(path).read_text())
    out = {}
    for f in d['faces']:
        if f.get('sign'):
            r, c, h = f['face']
            out[CellPose(Cell(int(r), int(c)), Heading.parse(str(h)))] = norm_label(f['sign'])
    return out


def run_fit(rec: str, maze: str, signs: str | None, offset, min_range: float) -> None:
    d = yaml.safe_load(Path(rec).read_text())
    grid = MazeGrid.from_yaml(maze)
    samples = [Sample(s['x'], s['y'], s['yaw'], s['bearing'], norm_label(s['label']))
               for s in d['samples']]
    truth = load_signs(signs) if signs else None
    pairs = assign_faces(grid, samples, offset, truth, min_range=min_range)
    print(f'{len(samples)} detections, {len(pairs)} used '
          f'(range >= {min_range} m, near a face center{", label = known sign" if truth else ""})')
    fit = fit_delta(grid, pairs, offset)
    print(f'camera yaw delta = {math.degrees(fit.delta):+.2f} deg '
          f'(+- {math.degrees(fit.delta_std):.2f}, residual rms {math.degrees(fit.rms):.2f} deg)')
    print(f'naive median (signs assumed centered): {math.degrees(fit.median_naive):+.2f} deg')
    print('per face: views, fitted sign offset along the wall (cm)')
    for f, lat in fit.laterals.items():
        print(f'  {f}: {fit.counts[f]:4d}  {lat * 100:+5.1f}')


def record(args, ros_args) -> None:
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformException, TransformListener

    from team85_final_interfaces.msg import SignDetectionArray

    class Calib(Node):
        def __init__(self):
            super().__init__('calib_camera')
            self.tf = Buffer()
            TransformListener(self.tf, self)
            self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
            self.create_subscription(SignDetectionArray, args.topic, self.on_dets, 10)
            self.create_subscription(Odometry, '/odom', self.on_odom, 10)
            self.odom_yaw = None
            self.samples = []
            self.state, self.since, self.turned, self.last_yaw = 'DWELL', None, 0.0, None
            self.steps_done = 0
            self.n_steps = round(360 / args.step) if args.spin else 1
            self.done = False
            self.create_timer(0.05, self.tick)

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_odom(self, m):
            q = m.pose.pose.orientation
            self.odom_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

        def pose(self, stamp):
            try:
                t = self.tf.lookup_transform(args.frame, args.base, Time.from_msg(stamp))
            except TransformException:
                return None
            q = t.transform.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            return t.transform.translation.x, t.transform.translation.y, yaw

        def on_dets(self, msg):
            # Only frames taken while standing still: settle time after each stop.
            if self.state != 'DWELL' or self.since is None:
                return
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if t < self.since + args.settle:
                return
            p = self.pose(msg.header.stamp)
            if p is None:
                return
            for d in msg.detections:
                if d.confidence >= args.min_conf:
                    self.samples.append({'x': p[0], 'y': p[1], 'yaw': p[2],
                                         'bearing': float(d.bearing), 'label': d.label,
                                         'conf': float(d.confidence), 'width': float(d.width)})

        def tick(self):
            if self.odom_yaw is None or self.done:
                return
            now = self.now()
            if self.state == 'DWELL':
                if self.since is None:
                    self.since = now
                if now - self.since >= args.settle + args.dwell:
                    self.steps_done += 1
                    if self.steps_done >= self.n_steps:
                        self.finish()
                        return
                    self.state, self.turned, self.last_yaw = 'TURN', 0.0, self.odom_yaw
                return
            dy = math.atan2(math.sin(self.odom_yaw - self.last_yaw),
                            math.cos(self.odom_yaw - self.last_yaw))
            self.turned += dy
            self.last_yaw = self.odom_yaw
            left = math.radians(args.step) - self.turned
            cmd = Twist()
            if left > math.radians(1.0):
                cmd.angular.z = max(0.15, min(args.turn_speed, 1.5 * left))
                self.cmd.publish(cmd)
            else:
                self.cmd.publish(cmd)
                self.state, self.since = 'DWELL', None
                self.get_logger().info(f'stop {self.steps_done + 1}/{self.n_steps}, '
                                       f'{len(self.samples)} detections so far')

        def finish(self):
            self.cmd.publish(Twist())
            self.done = True

    rclpy.init(args=ros_args)
    node = Calib()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd.publish(Twist())
    out = Path(args.out)
    old = yaml.safe_load(out.read_text())['samples'] if args.append and out.exists() else []
    out.write_text(yaml.safe_dump({'samples': old + node.samples}))
    print(f'{len(node.samples)} detections recorded ({len(old) + len(node.samples)} in {out})')
    node.destroy_node()
    rclpy.try_shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--out', default='calib_camera.yaml', help='recording file to write')
    ap.add_argument('--append', action='store_true', help='add to an existing recording')
    ap.add_argument('--fit', help='only fit this recording (no ROS)')
    ap.add_argument('--signs', help='graph yaml with the known sign per face (drops misreads)')
    ap.add_argument('--maze', default=None, help='maze yaml (default: package config/maze.yaml)')
    ap.add_argument('--offset-x', type=float, default=0.025, help='camera x in base_link (m)')
    ap.add_argument('--offset-y', type=float, default=0.0)
    ap.add_argument('--min-range', type=float, default=0.8, help='m, closer signs are skipped')
    ap.add_argument('--no-spin', dest='spin', action='store_false', help='record only, no turning')
    ap.add_argument('--step', type=float, default=30.0, help='deg per turn step')
    ap.add_argument('--dwell', type=float, default=2.5, help='s recording at each stop')
    ap.add_argument('--settle', type=float, default=0.7, help='s after a stop before recording')
    ap.add_argument('--turn-speed', type=float, default=0.4, help='rad/s')
    ap.add_argument('--min-conf', type=float, default=0.6)
    ap.add_argument('--topic', default='/sign_detections')
    ap.add_argument('--frame', default='map')
    ap.add_argument('--base', default='base_link')
    args, ros_args = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    if args.maze is None:
        from ament_index_python.packages import get_package_share_directory
        args.maze = str(Path(get_package_share_directory('team85_final')) / 'config' / 'maze.yaml')
    offset = (args.offset_x, args.offset_y)
    if args.fit:
        run_fit(args.fit, args.maze, args.signs, offset, args.min_range)
        return
    record(args, [sys.argv[0]] + ros_args)
    if args.signs:
        run_fit(args.out, args.maze, args.signs, offset, args.min_range)


if __name__ == '__main__':
    main()
