h1_start_gpu_telemetry() {
    local out="$1"
    local full="timestamp,power.draw,power.limit,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,clocks_event_reasons.sw_thermal_slowdown"
    local basic="timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu"
    local fields="$full"
    nvidia-smi --query-gpu="$full" --format=csv,noheader > /dev/null 2>&1 || fields="$basic"
    nvidia-smi --query-gpu="$fields" --format=csv -l 2 > "$out" 2>&1 &
    H1_TELEMETRY_PID=$!
}
