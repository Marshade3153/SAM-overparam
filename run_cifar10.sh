#!/bin/bash

set -euo pipefail

export CUDA_MPS_PIPE_DIRECTORY=""
export XLA_PYTHON_CLIENT_PREALLOCATE=false

mkdir -p logs/cifar10 results/cifar10

filters=(4 16 64)
rhos=(0.05 0.2)
seeds=(0)
epochs=100

run_experiment() {
    local f="$1"
    local optimizer="$2"
    local rho="$3"
    local seed="$4"

    local name="${optimizer}_f${f}_rho${rho}_seed${seed}_${epochs}ep"
    local logfile="logs/cifar10/$name.log"

    if [ -f "$logfile" ] && grep -q "Best test acc" "$logfile"; then
        echo "Skipping completed experiment: $name"
        return
    fi

    echo "Starting $name at $(date)"

    python -u main.py \
        --config=configs/cifar10_resnet18.py \
        --workdir="results/cifar10/$name" \
        --config.optimizer="$optimizer" \
        --config.num_filters="$f" \
        --config.num_epochs="$epochs" \
        --config.rho="$rho" \
        --config.seed="$seed" \
        2>&1 | tee "$logfile"

    echo "Finished $name at $(date)"
}

for f in "${filters[@]}"; do
    for seed in "${seeds[@]}"; do

        run_experiment "$f" sgd 0.0 "$seed"

        for rho in "${rhos[@]}"; do
            run_experiment "$f" sam "$rho" "$seed"
        done

    done
done

echo "All experiments completed at $(date)"
