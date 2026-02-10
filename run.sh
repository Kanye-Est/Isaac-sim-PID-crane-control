#!/bin/bash
# Convenience script to run crane control
# Usage: ./run.sh [1d|2d] [args...]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Find IsaacLab root (assuming this project is in source/ directory)
ISAACLAB_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

if [ ! -f "$ISAACLAB_ROOT/isaaclab.sh" ]; then
    echo "Error: Cannot find isaaclab.sh"
    echo "Please ensure this project is placed in IsaacLab/source/ directory"
    echo "Or set ISAACLAB_ROOT environment variable"
    exit 1
fi

MODE=${1:-1d}
shift

case $MODE in
    1d|1D)
        echo "Running 1D control (main cart only)..."
        "$ISAACLAB_ROOT/isaaclab.sh" -p "$SCRIPT_DIR/src/run_crane_control.py" "$@"
        ;;
    2d|2D)
        echo "Running 2D control (main cart + trolley)..."
        "$ISAACLAB_ROOT/isaaclab.sh" -p "$SCRIPT_DIR/src/run_crane_2d_control.py" "$@"
        ;;
    *)
        echo "Usage: $0 [1d|2d] [arguments]"
        echo ""
        echo "Modes:"
        echo "  1d  - 1D control (main cart only)"
        echo "  2d  - 2D control (main cart + trolley)"
        echo ""
        echo "Examples:"
        echo "  $0 1d --target_pos 50"
        echo "  $0 2d --main_cart_pos 50 --trolley_pos 5"
        echo "  $0 1d --target_pos 50 --headless"
        ;;
esac
