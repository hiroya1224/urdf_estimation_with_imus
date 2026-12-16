#!/usr/bin/env python3
"""Record the relative pose estimates published by extleastsq_estim_imu_relpose.py and
compare the final one with the ground truth of the README sample
(position [-0.200, 0, 0] m, rotation wxyz [1, 0, 0, 0] up to sign).

Exits after `--idle` seconds without new estimates (once at least one was received) or after
`--timeout` seconds. Prints the result and exits with 0 (PASS) or 1 (FAIL).
"""
import argparse
import os
import sys

import numpy as np
import rospy
from urdf_estimation_with_imus.msg import PoseWithCovAndBingham


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="/estimated_relative_pose/imu0__to__imu1")
    parser.add_argument("--gt_pos", type=float, nargs=3, default=[-0.200, 0.0, 0.0])
    parser.add_argument("--gt_quat", type=float, nargs=4, default=[1.0, 0.0, 0.0, 0.0])
    parser.add_argument("--pos_tol", type=float, default=float(os.environ.get("POS_TOL", "0.02")))
    parser.add_argument("--rot_tol_deg", type=float, default=float(os.environ.get("ROT_TOL_DEG", "5.0")))
    parser.add_argument("--idle", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--csv", default="")
    args = parser.parse_args(rospy.myargv()[1:])

    rospy.init_node("demo_eval_relpose", anonymous=True)
    received = []

    def callback(msg):
        p = msg.pose.position
        q = msg.pose.orientation
        received.append((rospy.get_time(), msg.header.stamp.to_sec(),
                         p.x, p.y, p.z, q.w, q.x, q.y, q.z))

    rospy.Subscriber(args.topic, PoseWithCovAndBingham, callback, queue_size=1000)
    start = rospy.get_time()
    rate = rospy.Rate(10)
    while not rospy.is_shutdown():
        now = rospy.get_time()
        if received and now - received[-1][0] > args.idle:
            break
        if now - start > args.timeout:
            break
        rate.sleep()

    if args.csv:
        with open(args.csv, "w") as f:
            f.write("stamp,x,y,z,qw,qx,qy,qz\n")
            for r in received:
                f.write(",".join("{:.9g}".format(v) for v in r[1:]) + "\n")

    if not received:
        print("[demo] no estimate received on {}".format(args.topic))
        print("[demo] RESULT: FAIL")
        return 1

    last = np.array(received[-1][2:])
    pos, quat = last[:3], last[3:]
    quat = quat / np.linalg.norm(quat)
    gt_pos = np.array(args.gt_pos)
    gt_quat = np.array(args.gt_quat) / np.linalg.norm(args.gt_quat)
    pos_err = float(np.linalg.norm(pos - gt_pos))
    rot_err_deg = float(np.degrees(2.0 * np.arccos(min(1.0, abs(float(quat @ gt_quat))))))

    np.set_printoptions(precision=6, suppress=False, linewidth=200)
    print("[demo] estimates received : {}".format(len(received)))
    print("[demo] final position [m] : {}   (ground truth {})".format(pos, gt_pos))
    print("[demo] final rotation wxyz: {}   (ground truth +/-{})".format(quat, gt_quat))
    print("[demo] position error     : {:.4f} m (tolerance {} m)".format(pos_err, args.pos_tol))
    print("[demo] rotation error     : {:.3f} deg (tolerance {} deg)".format(rot_err_deg, args.rot_tol_deg))
    ok = pos_err < args.pos_tol and rot_err_deg < args.rot_tol_deg
    print("[demo] RESULT: {}".format("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
