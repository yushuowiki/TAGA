#!/bin/bash

# Set variables similar to pretrain.sh
OUTPUT_DIR="./cls_clintox_viz"

# Create output directory
mkdir -p $OUTPUT_DIR

# Run the attention visualization script with parameters
CUDA_VISIBLE_DEVICES=1 python ./llm_atten_map.py \
    --model_path "./checkpoints/dataset/adaptive_entropy/"\
    --model_base "./llm_ckpt"\
    --use_task "cls"\
    --use_dataset "dataset"\
    --conv_mode "v1" \
    --batch_size 2\

echo "Attention visualization completed. Results saved to $OUTPUT_DIR"