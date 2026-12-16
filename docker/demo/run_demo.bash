#!/bin/bash
# Headless version of the README "Estimation Demo with rosbag" (urdf_estimation_with_imus).
# 1) calibrate the two IMUs on the calibration bag, 2) estimate the imu0 -> imu1 relative pose
# on the sample bag, 3) compare the final estimate with the README ground truth.
# Prints "[demo] RESULT: PASS|FAIL" and exits with 0|1.
set -u

source /opt/ros/noetic/setup.bash
source "${WS:-$HOME/catkin_ws}/devel/setup.bash"

PKG_DIR="$(rospack find urdf_estimation_with_imus)"
CALIB_RATE="${CALIB_RATE:-3.0}"
SAMPLE_RATE="${SAMPLE_RATE:-1.0}"
OUT="${DEMO_OUT:-$(mktemp -d)}"
mkdir -p "${OUT}"
CALIB_YAML="${PKG_DIR}/config/imu_calibparams.yaml"
echo "[demo] package: ${PKG_DIR}"
echo "[demo] logs   : ${OUT}"

PIDS=()
cleanup() {
    for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null; done
    sleep 2
    for p in "${PIDS[@]}"; do kill -KILL "$p" 2>/dev/null; done
}
trap cleanup EXIT

# start from an empty calibration file so the full calibration is run
: > "${CALIB_YAML}"

roscore > "${OUT}/roscore.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 30); do rosparam list > /dev/null 2>&1 && break; sleep 1; done

# /symbolic_robot_description (twoimus.launch without the rosserial nodes)
roslaunch urdf_estimation_with_imus twoimus.launch noserial:=true > "${OUT}/twoimus.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 30); do rosparam get /symbolic_robot_description > /dev/null 2>&1 && break; sleep 1; done

roslaunch urdf_estimation_with_imus imu_preproc.launch > "${OUT}/imu_preproc.log" 2>&1 &
PIDS+=($!)
sleep 5

echo "[demo] step 1: IMU calibration (rosbag play -r ${CALIB_RATE} twoimus_200mm_for_calibration.bag)"
T0=$(date +%s)
rosbag play -q -r "${CALIB_RATE}" "${PKG_DIR}/bags/sample/twoimus_200mm_for_calibration.bag" > "${OUT}/rosbag_calib.log" 2>&1
for _ in $(seq 1 30); do [ -s "${CALIB_YAML}" ] && break; sleep 1; done
echo "[demo] calibration took $(( $(date +%s) - T0 )) s"
if [ ! -s "${CALIB_YAML}" ]; then
    echo "[demo] calibration did not finish (empty ${CALIB_YAML}); last calibrator lines:"
    grep -E "Do not move|Rotate your robot" "${OUT}/imu_preproc.log" | tail -n 3
    echo "[demo] RESULT: FAIL"
    exit 1
fi
cp "${CALIB_YAML}" "${OUT}/imu_calibparams.yaml"
echo "[demo] calibration parameters:"
sed 's/^/[demo]   /' "${CALIB_YAML}"

echo "[demo] step 2: relative pose estimation imu0 -> imu1 (rosbag play -r ${SAMPLE_RATE} twoimus_200mm_sample.bag)"
rosrun urdf_estimation_with_imus extleastsq_estim_imu_relpose.py --this imu0 --child imu1 > "${OUT}/estimator.log" 2>&1 &
PIDS+=($!)
python3 "${PKG_DIR}/docker/demo/eval_relpose.py" --csv "${OUT}/estimates.csv" > "${OUT}/eval.log" 2>&1 &
EVAL_PID=$!
sleep 5
rosbag play -q -r "${SAMPLE_RATE}" "${PKG_DIR}/bags/sample/twoimus_200mm_sample.bag" > "${OUT}/rosbag_sample.log" 2>&1
wait "${EVAL_PID}"
STATUS=$?

echo "[demo] last estimator output:"
grep -E "position|rotation" "${OUT}/estimator.log" | tail -n 2 | sed 's/^/[demo]   /'
echo "[demo] step 3: comparison with the README ground truth"
cat "${OUT}/eval.log"
exit "${STATUS}"
