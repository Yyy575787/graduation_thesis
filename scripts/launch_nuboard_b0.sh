#!/usr/bin/env bash
# Replay the recorded single-scenario IDMPlanner B0 pair (not a new simulation).
set -euo pipefail
source "$HOME/nuplan/nuplan12-sim.env"

port=${PORT:-5006}
if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
    printf 'PORT 必须是 1 到 65535 之间的端口号。\n' >&2
    exit 2
fi
port=$((10#$port))

log_name='2021.05.12.22.00.38_veh-35_01008_01518'
scenario_type='starting_straight_traffic_light_intersection_traversal'
scenario_token='69e109f6e2a85ab4'
db_file="$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/mini/$log_name.db"
runs="$NUPLAN_EXP_ROOT/exp/simulation"
nr_dir="$runs/closed_loop_nonreactive_agents/20261204_smoke_B0_NR_s0_01"
r_dir="$runs/closed_loop_reactive_agents/20261204_smoke_B0_R_s0_01"
# Use the saved map view: devkit creates .maplocks here, not on T7.
export NUPLAN_MAPS_ROOT="$NUPLAN_EXP_ROOT/exp/nuboard_b0_maps"

for path in "$db_file" "$NUPLAN_MAPS_ROOT/nuplan-maps-v1.0.json"; do
    [[ -r "$path" ]] || { printf '回放缺少可读文件：%s\n' "$path" >&2; exit 1; }
done
for dir in "$nr_dir" "$r_dir"; do
    [[ -d "$dir" ]] && compgen -G "$dir/*.nuboard" >/dev/null &&
        compgen -G "$dir/simulation_log/*/$scenario_type/$log_name/$scenario_token/*.msgpack.xz" >/dev/null ||
        { printf '回放目录或轨迹缺失：%s\n' "$dir" >&2; exit 1; }
done
command -v conda >/dev/null || { printf '找不到 conda，请先初始化 Conda。\n' >&2; exit 1; }
unset PYTHONPATH NUPLAN_HYDRA_CONFIG_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 NUPLAN_DATA_STORE=local
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg

printf '1. 浏览器打开 http://localhost:%s/\n' "$port"
printf '   SSH 远程连接：ssh -L %s:127.0.0.1:%s <user>@<host>\n' "$port" "$port"
printf '2. 点击 Scenarios → 齿轮（Settings）。\n'
printf '3. 选择 Scenario Type: %s → Log: %s → Scenario Name: %s。\n' "$scenario_type" "$log_name" "$scenario_token"
printf '   点击 Query Scenario；可分别点击两组画面的 play，切换前先停止当前播放。Ctrl+C 停止服务。\n'

# Upstream v1.2 does not expose a bind address or a browser-launch switch in Hydra.
# Keep the original app and restrict just the embedded HTTP server to localhost.
exec conda run -n nuplan12-sim --no-capture-output python -c '
from bokeh.server.server import Server
from nuplan.planning.nuboard import nuboard
from nuplan.planning.script.run_nuboard import main

class LoopbackServer(Server):
    def __init__(self, *args, **kwargs):
        port = kwargs["port"]
        kwargs["address"] = "127.0.0.1"
        kwargs["allow_websocket_origin"] = [f"127.0.0.1:{port}", f"localhost:{port}"]
        super().__init__(*args, **kwargs)

    def show(self, *args, **kwargs):
        pass  # The user opens the printed URL, including for SSH sessions.

nuboard.Server = LoopbackServer
main()
' scenario_builder=nuplan_mini "scenario_builder.db_files=['$db_file']" \
    "simulation_path=['$nr_dir','$r_dir']" "port_number=$port"
