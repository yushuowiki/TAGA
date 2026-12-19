#!/bin/bash

# Set variables similar to pretrain.sh
OUTPUT_DIR="./rg_atten_pad_dataset"

# Create output directory
mkdir -p $OUTPUT_DIR

# Run the attention visualization script with parameters
CUDA_VISIBLE_DEVICES=2 python ./llm_atten_map.py \
    --model_path "./checkpoints/qm9_3"\
    --model_base "./llm_ckpt"\
    --use_task "rg"\
    --use_dataset "qm9"\
    --conv_mode "v1" \
    --batch_size 4\

echo "Attention visualization completed. Results saved to $OUTPUT_DIR"