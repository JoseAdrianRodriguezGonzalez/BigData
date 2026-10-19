#!/bin/bash
# Run experiments script for 5-fold CV + Learning Curves
# Usage: ./run_experiments.sh [quick|full]

set -e

MODE=${1:-full}
PROJECT_DIR="/home/laviria/Documentos/temporal/Uni_Jorge/BigData/proyecto2"

cd "$PROJECT_DIR"

echo "=========================================="
echo "Running Experiments - Mode: $MODE"
echo "=========================================="

case $MODE in
    quick)
        echo "Running quick test with sampleFraction=0.1..."
        SAMPLE_FRAC=0.1
        ;;
    full)
        echo "Running full dataset experiment..."
        SAMPLE_FRAC=1.0
        ;;
    *)
        echo "Usage: $0 [quick|full]"
        exit 1
        ;;
esac

# Clean previous outputs
echo "Cleaning previous outputs..."
rm -rf output/* plots/*

# Compile
echo "Compiling project..."
sbt compile

if [ $? -ne 0 ]; then
    echo "Compilation failed!"
    exit 1
fi

echo "Compilation successful!"

# Run experiment based on mode
if [ "$MODE" = "quick" ]; then
    echo "Running quick test (sampleFraction=0.1)..."
    sbt "runMain replica.RDDPipeline data/Rest-Mex_2025_train.csv data/binary_rdd models_rdd 0.1"
else
    echo "Running 5-Fold CV + Learning Curves..."
    
    # Run 5-fold CV with learning curves
    # This will be implemented in the Scala code
    echo "Running 5-Fold Cross-Validation with Learning Curves..."
    
    # We'll run the pipeline with the CV config
    sbt "runMain replica.CrossValidatorPipeline data/Rest-Mex_2025_train.csv data/binary_rdd models_rdd 1.0"
fi

if [ $? -eq 0 ]; then
    echo "=========================================="
    echo "Experiment completed successfully!"
    echo "=========================================="
    
    # Generate visualizations if outputs exist
    if [ -f "output/learning_curves.json" ]; then
        echo "Generating learning curves plots..."
        python3 generate_learning_curves_plots.py
    fi
    
    if [ -f "output/cv_results.json" ]; then
        echo "Generating CV report..."
        python3 generate_cv_report.py
    fi
    
    echo "Outputs available in:"
    echo "  - output/ (metrics, confusion matrices)"
    echo "  - plots/ (visualizations)"
else
    echo "=========================================="
    echo "Experiment FAILED!"
    echo "=========================================="
    exit 1
fi