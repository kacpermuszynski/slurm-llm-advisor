_h1_dir="$PWD"
type module > /dev/null 2>&1 || source /etc/profile > /dev/null 2>&1
cd "$_h1_dir" || { echo "[!] cannot return to $_h1_dir"; exit 1; }
unset _h1_dir
module load cuda/13.2 || { echo "[!] module load cuda/13.2 failed"; exit 1; }
nvcc --version 2>/dev/null | grep -q "release 13.2" || { echo "[!] CUDA 13.2 not active (nvcc: $(command -v nvcc))"; exit 1; }
