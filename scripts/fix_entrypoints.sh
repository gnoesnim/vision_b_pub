#!/usr/bin/env bash
# colcon --symlink-install leaves #!/usr/bin/python3 on console_scripts.
# Point ROS entry points at the workspace venv (mediapipe/opencv live there).
set -euo pipefail
WS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="${WS_ROOT}/vitamin_d/bin/python3"
LIB_DIR="${WS_ROOT}/install/vitamin_d/lib/vitamin_d"

if [[ ! -x "${VENV_PY}" ]]; then
  echo "venv python not found: ${VENV_PY}" >&2
  exit 1
fi

for script in "${LIB_DIR}/pub_gaze_error_node" "${LIB_DIR}/vitamin_d_node"; do
  if [[ -f "${script}" ]]; then
    sed -i "1s|.*|#!${VENV_PY}|" "${script}"
  fi
done

echo "entry points -> ${VENV_PY}"
