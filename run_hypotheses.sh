#!/bin/bash

set -euo pipefail

export CUDA_MPS_PIPE_DIRECTORY=""
export XLA_PYTHON_CLIENT_PREALLOCATE=false

mkdir -p logs/hypotheses results/hypotheses

filters=64
rho=0.2
epochs=100
seed=0

run_experiment() {
    local hyp="$1"
    local dataset="$2"
    local optimizer="$3"
    local batch="$4"
    local r="$5"

    local name="${hyp}_${dataset}_${optimizer}_f${filters}_bs${batch}_rho${r}_seed${seed}_${epochs}ep"
    local logfile="logs/hypotheses/${name}.log"

    if [ -f "$logfile" ] && grep -q "Best test acc" "$logfile"; then
        echo "Skipping completed experiment: $name"
        return
    fi

    echo "Starting $name at $(date)"

    python -u main.py \
        --config=configs/cifar10_resnet18.py \
        --workdir="results/hypotheses/$name" \
        --config.dataset="$dataset" \
        --config.optimizer="$optimizer" \
        --config.num_filters="$filters" \
        --config.batch_size="$batch" \
        --config.rho="$r" \
        --config.num_epochs="$epochs" \
        --config.seed="$seed" \
        2>&1 | tee "$logfile"

    echo "Finished $name at $(date)"
}

# Hypothesis 1: Effect of batch size
for batch in 50 250; do
    run_experiment h1 cifar10 sgd "$batch" 0.0
    run_experiment h1 cifar10 sam "$batch" "$rho"
done

# Hypothesis 2: Effect of gradient normalization
run_experiment h2 cifar10 usam 128 "$rho"

# Hypothesis 3: Effect of dataset complexity
run_experiment h3 cifar100 sgd 128 0.0
run_experiment h3 cifar100 sam 128 "$rho"

echo "All hypothesis experiments completed at $(date)"
