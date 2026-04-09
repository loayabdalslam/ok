#!/bin/bash
# OK Runtime - Installation Script
# 
# Usage:
#   chmod +x install.sh
#   ./install.sh

set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║          OK Runtime - Installation Script                ║"
echo "║     Lightweight LLM Inference for Old Laptops            ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Check Python version
echo "Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
    echo "✓ Found Python $PYTHON_VERSION"
else
    echo "✗ Python 3.9+ not found. Please install Python first."
    echo "  Download from: https://www.python.org/downloads/"
    exit 1
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install core dependencies
echo ""
echo "Installing core dependencies..."
pip install -r requirements.txt

# Optional: Install full dependencies
echo ""
read -p "Install full dependencies? (psutil, sentencepiece, rich, flask) [y/N]: " INSTALL_FULL
if [[ "$INSTALL_FULL" =~ ^[Yy]$ ]]; then
    echo "Installing full dependencies..."
    pip install psutil sentencepiece rich flask matplotlib
fi

# Install OK Runtime in development mode
echo ""
echo "Installing OK Runtime in development mode..."
pip install -e .

# Verify installation
echo ""
echo "Verifying installation..."
python -c "from ok import OKRuntime, OKConfig; print('✓ OK Runtime imported successfully')"

# Show next steps
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║              Installation Complete! 🎉                   ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Next steps:"
echo "  1. Activate virtual environment:"
echo "     source venv/bin/activate"
echo ""
echo "  2. Download a GGUF model:"
echo "     pip install huggingface-hub"
echo "     huggingface-cli download TheBloke/qwen-7B-GGUF qwen-7b.Q4_K_M.gguf"
echo ""
echo "  3. Run inference:"
echo "     ok run path/to/model.gguf -p \"Hello, AI!\""
echo ""
echo "  4. Start API server:"
echo "     ok serve path/to/model.gguf --port 8000"
echo ""
echo "  5. Run experiments:"
echo "     ok experiment path/to/model.gguf"
echo ""
echo "Documentation:"
echo "  README.md          - Full documentation"
echo "  docs/QUICKSTART.md - Quick start guide"
echo "  docs/ARCHITECTURE.md - Technical details"
echo ""
echo "Enjoy running large models on your old laptop! 🚀"
