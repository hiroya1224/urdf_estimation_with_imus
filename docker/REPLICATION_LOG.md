---
venue: IROS
year: 2024
repo: hiroya1224__urdf_estimation_with_imus
url: https://github.com/hiroya1224/urdf_estimation_with_imus
commit: f5ee44f
paper: A Robot Kinematics Model Estimation Using Inertial Sensors for On-Site Building Robotics
languages: Python, C++ (pybind11 extension)
ros: ROS 1 Noetic
upstream_docker: Dockerfile works (docker/Dockerfile.test builds; it clones tag v1.0.0-paperedition and only opens a shell)
replication_files: docker/Dockerfile.demo, docker/demo/run_demo.bash, docker/demo/eval_relpose.py
base_image: osrf/ros:noetic-desktop-full
gpu_required: "no"
data: bundled (bags/sample, two rosbags, 10 MB)
demo: README rosbag demo headless - IMU calibration on the calibration bag, extended-least-squares/Bingham estimation of the imu0->imu1 relative pose on the sample bag, final estimate compared with the README ground truth
run_command: docker build -f docker/Dockerfile.demo -t osrr/hiroya1224__urdf_estimation_with_imus:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e ROS_DOMAIN_ID=38 osrr/hiroya1224__urdf_estimation_with_imus:demo
result: partial
result_detail: "README sample reproduced (2 identical runs): calibration of 2 IMUs, 1378 estimates, final position [-0.19708, 0.00315, -0.00376] m vs README [-0.19706, 0.00317, -0.00375] (error to GT 5.7 mm), rotation identical to README to 6 digits (1.80 deg from identity); paper's robot-arm/building-robot experiments not reproducible (no data/hardware); pypkg tests stale"
fixes: none in upstream code; pinned pip versions for Python 3.8 (numpy 1.24.4, scipy 1.10.1, matplotlib 3.7.5, pybind11 2.13.6, BinghamNLL@dev-v1.0); skipped optional opencv-python; twoimus.launch run with noserial:=true; headless evaluator node replaces the matplotlib visualizer
image_size: 4.9 GB
build_minutes: 2
work_minutes: 30
date: "2026-12-16"
---

## Summary

ROS 1 Noetic package + Python package (`imu_relpose_estim`, with a pybind11 extension) that
estimates the relative pose between two IMUs (position by extended sequential least squares,
rotation as a Bingham distribution) to fill a symbolic URDF. The upstream `docker/Dockerfile.test`
builds as is. A headless demo (`docker/Dockerfile.demo`) runs the README "Estimation Demo with
rosbag" end to end on the bundled bags and checks the final estimate against the README ground
truth: position error 5.7 mm, rotation error 1.80 deg, matching the README's expected output to
4-6 significant digits. Marked `partial` because only the bundled two-IMU sample (the repository's
reference result) could be run; the paper's robot experiments need hardware/data that are not
released.

## Repository

- `scripts/`: ROS nodes (`imu_preprocessor.py`, `imu_calibrator.py`, `extleastsq_estim_imu_relpose.py`,
  `relpose_visualizer.py` (matplotlib GUI), `robot_description_setter.py`, ...).
- `pypkg/`: `imu_relpose_estim` (estimator, preprocessing, Bingham/rotation helpers) +
  `exts/noisecov_helper.cpp` (pybind11). Depends on `BinghamNLL` (author's GitHub, tag dev-v1.0).
- `launch/`, `symbolic_models/` (`twoimus.symburdf`, `kinovo.symburdf`), `msg/` (3 messages).
- `bags/sample/`: `twoimus_200mm_for_calibration.bag` (185 s, 23227 Imu msgs) and
  `twoimus_200mm_sample.bag` (22 s, 2774 msgs), plus PDF plots.
- `docker/Dockerfile.test`, `docker/Dockerfile.debug`, `docker/docker-compose.yml` (interactive shells).
- `pypkg/tests/`: stale scripts.

## Steps

1. Read README, Dockerfiles, launch files and scripts. The README gives a 6-terminal rosbag demo
   with the expected output (`position [-0.19706455 0.00316656 -0.00375119]`,
   `rotation(wxyz) [9.99877238e-01 -9.64530793e-04 -7.83922661e-03 -1.35323849e-02]`) and the
   ground truth (position [-0.2, 0, 0], identity rotation).
2. Built the upstream `docker/Dockerfile.test` unchanged (`osrr/...:upstream`, 5.4 GB): OK in ~1 min
   (base `osrf/ros:noetic-desktop-full` was cached). It clones tag `v1.0.0-paperedition` (858d81a)
   instead of using the local checkout and only starts a shell; pip resolved numpy 1.24.4,
   scipy 1.10.1, matplotlib 3.7.5, opencv-python 5.1.0.95, BinghamNLL 1.0.0.
3. Wrote `docker/Dockerfile.demo`: same base, apt `python3-pip python3-catkin-tools`, pinned pip
   deps (opencv-python skipped: listed as optional, not imported), `pip3 install pypkg/`
   (builds the pybind11 extension), non-root user `demo`, `catkin build -j3` (messages only).
4. Wrote `docker/demo/run_demo.bash`: roscore; `twoimus.launch noserial:=true` (only sets
   `/symbolic_robot_description`, no rosserial); `imu_preproc.launch`; empties
   `config/imu_calibparams.yaml` so the full calibration runs; `rosbag play -r 3` calibration bag
   (README rate); waits for the calibration yaml; starts the estimator and
   `docker/demo/eval_relpose.py` (subscribes to `/estimated_relative_pose/imu0__to__imu1`, stops
   5 s after the last estimate, writes a CSV, compares the last estimate with the ground truth:
   tolerances 0.02 m / 5 deg, configurable); plays the sample bag at 1x.
5. First run with a bind-mounted output dir failed with `Permission denied` (container uid vs
   host uid); fixed by making the host directory writable (the default uses `mktemp -d`).
6. Second run: PASS. A third run with the plain documented command (no mount): identical numbers.
7. Tried the `pypkg/tests` scripts: `test_rotation_helper.py` prints `True`; the others import
   modules that no longer exist (`estimator.kalman`, `estimator.leastsq`,
   `utils.nextxcov_helper`) or need `tqdm`; not part of the demo.

All containers ran with `--cpus=3`, `-e NVIDIA_VISIBLE_DEVICES=void`, `-e ROS_DOMAIN_ID=38`
(ROS 1: the master runs inside the container, so the domain id is not used); catkin build with
`-j3`. No GPU used.

## Result

```
[demo] step 1: IMU calibration (rosbag play -r 3.0 twoimus_200mm_for_calibration.bag)
[demo] calibration took 62 s
[demo] calibration parameters:
[demo]   sample0000:
[demo]     acc_bias: [-0.2167, -0.0433, 0.7211] ...
[demo] step 2: relative pose estimation imu0 -> imu1 (rosbag play -r 1.0 twoimus_200mm_sample.bag)
[demo] last estimator output:
[demo]   [WARN] [1797457184.523730]: position      : [-0.19708105  0.00314588 -0.00375557]
[demo]   [WARN] [1797457184.524403]: rotation(wxyz): [ 9.99877238e-01 -9.64534359e-04 -7.83920694e-03 -1.35324098e-02]
[demo] step 3: comparison with the README ground truth
[demo] estimates received : 1378
[demo] final position [m] : [-0.19708   0.003146 -0.003755]   (ground truth [-0.2  0.   0. ])
[demo] final rotation wxyz: [ 9.998772e-01 -9.645261e-04 -7.839173e-03 -1.353239e-02]   (ground truth +/-[1. 0. 0. 0.])
[demo] position error     : 0.0057 m (tolerance 0.02 m)
[demo] rotation error     : 1.796 deg (tolerance 5.0 deg)
[demo] RESULT: PASS
```

README expected output: position `[-0.19706455 0.00316656 -0.00375119]`, rotation
`[9.99877238e-01 -9.64530793e-04 -7.83922661e-03 -1.35323849e-02]`: agreement to ~0.02 mm in
position and to 6 digits in rotation. Total run ~1 min 45 s.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/hiroya1224__urdf_estimation_with_imus.git
cd hiroya1224__urdf_estimation_with_imus
docker build -f docker/Dockerfile.demo -t urdf_estimation_with_imus:demo .
docker run --rm urdf_estimation_with_imus:demo
# keep the logs, calibration yaml and estimates CSV:
mkdir -m 777 out && docker run --rm -e DEMO_OUT=/home/demo/out -v $PWD/out:/home/demo/out urdf_estimation_with_imus:demo
```

Options: `-e CALIB_RATE=3.0 -e SAMPLE_RATE=1.0 -e POS_TOL=0.02 -e ROT_TOL_DEG=5.0`.

## Limitations / notes

- Only the bundled two-IMU sample (200 mm offset, fixed mount) was run. The paper's experiments
  (URDF estimation of a robot arm / building robot with IMU modules, `kinovo.launch`, `rcb4.launch`)
  need the robots and serial IMUs; no recordings of them are released.
- The estimator subscribes with `queue_size=1`, so it drops messages when the CPU is slow; results
  may vary slightly on slower machines (here two runs gave identical numbers).
- The calibration consumes ~11000 of the ~11600 interpolated samples of the calibration bag; with a
  much higher `CALIB_RATE` the publisher queue (100) could drop messages and calibration would not finish.
- `relpose_visualizer.py` (matplotlib GUI) is not used; the evaluator node replaces it headless.
- `pypkg/tests` are outdated (import removed modules).
- Upstream `config/imu_calibparams.yaml` is rewritten by the calibrator inside the container (as upstream does).

## Reviewer note (2026-12-16)

Partial stands. The README's two-IMU sample reproduces the expected output closely: position to within about 0.02 mm, and rotation to 6 digits. But the paper's experiments on the robot arm and the building robot cannot be run, because their recordings and hardware are not released, so none of the paper's numbers were compared.
