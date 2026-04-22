#!/bin/bash

set -e

IMG_DIR="imagenet_sample_images"
PYTHON_BIN="python"

echo "Running HW04 tests..."

mkdir -p test_outputs

run_test() {
    echo ""
    echo "Running: $*"
    $PYTHON_BIN hw04.py "$@"
}

check_outputs() {
    prefix="$1"
    for suffix in original saliency combined; do
        file="${prefix}_${suffix}.png"
        if [ ! -f "$file" ]; then
            echo "Missing output: $file"
            exit 1
        fi
    done
    echo "Verified outputs for $prefix"
}

# Feature mode, no classname
run_test --dnn alexnet  --image "$IMG_DIR/n03297495_espresso_maker.JPEG" --output test_outputs/test_alexnet_features
check_outputs "test_outputs/test_alexnet_features"

run_test --dnn convnext --image "$IMG_DIR/n03297495_espresso_maker.JPEG" --output test_outputs/test_convnext_features
check_outputs "test_outputs/test_convnext_features"

run_test --dnn swin     --image "$IMG_DIR/n03297495_espresso_maker.JPEG" --output test_outputs/test_swin_features
check_outputs "test_outputs/test_swin_features"

# Classname mode, espresso_maker
run_test --dnn alexnet  --image "$IMG_DIR/n03297495_espresso_maker.JPEG" --classname espresso_maker --output test_outputs/test_alexnet_espresso_maker
check_outputs "test_outputs/test_alexnet_espresso_maker"

run_test --dnn convnext --image "$IMG_DIR/n03297495_espresso_maker.JPEG" --classname espresso_maker --output test_outputs/test_convnext_espresso_maker
check_outputs "test_outputs/test_convnext_espresso_maker"

run_test --dnn swin     --image "$IMG_DIR/n03297495_espresso_maker.JPEG" --classname espresso_maker --output test_outputs/test_swin_espresso_maker
check_outputs "test_outputs/test_swin_espresso_maker"

# Classname mode, espresso
run_test --dnn alexnet  --image "$IMG_DIR/n07920052_espresso.JPEG" --classname espresso --output test_outputs/test_alexnet_espresso
check_outputs "test_outputs/test_alexnet_espresso"

run_test --dnn convnext --image "$IMG_DIR/n07920052_espresso.JPEG" --classname espresso --output test_outputs/test_convnext_espresso
check_outputs "test_outputs/test_convnext_espresso"

run_test --dnn swin     --image "$IMG_DIR/n07920052_espresso.JPEG" --classname espresso --output test_outputs/test_swin_espresso
check_outputs "test_outputs/test_swin_espresso"

# Classname mode, banana
run_test --dnn alexnet  --image "$IMG_DIR/n07753592_banana.JPEG" --classname banana --output test_outputs/test_alexnet_banana
check_outputs "test_outputs/test_alexnet_banana"

run_test --dnn convnext --image "$IMG_DIR/n07753592_banana.JPEG" --classname banana --output test_outputs/test_convnext_banana
check_outputs "test_outputs/test_convnext_banana"

run_test --dnn swin     --image "$IMG_DIR/n07753592_banana.JPEG" --classname banana --output test_outputs/test_swin_banana
check_outputs "test_outputs/test_swin_banana"

echo ""
echo "All tests completed successfully."
echo "Outputs are in test_outputs/"