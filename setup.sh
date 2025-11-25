#!/bin/bash

echo "============================================"
echo "Intelligent OCR Preprocessing API"
echo "============================================"

# Check if .env exists
if [ ! -f .env ]; then
    echo "Creating .env file from .env.example..."
    cp .env.example .env
    echo "✓ .env created. Please update with your configuration."
fi

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create storage directories
echo "Creating storage directories..."
mkdir -p storage/uploads
mkdir -p storage/processed

# Check if Tesseract is installed
echo "Checking Tesseract OCR..."
if ! command -v tesseract &> /dev/null; then
    echo "⚠ Tesseract OCR not found. Installing..."
    
    # Detect OS and install
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        if command -v brew &> /dev/null; then
            echo "Installing via Homebrew..."
            /opt/homebrew/bin/brew install tesseract || brew install tesseract
        else
            echo "❌ ERROR: Homebrew not found. Please install from https://brew.sh/"
            echo "Then run: brew install tesseract"
            exit 1
        fi
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        if command -v apt-get &> /dev/null; then
            echo "Installing via apt-get..."
            sudo apt-get update && sudo apt-get install -y tesseract-ocr
        elif command -v yum &> /dev/null; then
            echo "Installing via yum..."
            sudo yum install -y tesseract
        else
            echo "❌ ERROR: No package manager found. Please install Tesseract manually."
            exit 1
        fi
    else
        echo "❌ ERROR: Unsupported OS. Please install Tesseract manually:"
        echo "  - macOS: brew install tesseract"
        echo "  - Ubuntu/Debian: sudo apt-get install tesseract-ocr"
        echo "  - Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki"
        exit 1
    fi
    
    # Verify installation
    if command -v tesseract &> /dev/null; then
        echo "✓ Tesseract OCR installed successfully"
        tesseract --version | head -n 1
    else
        echo "❌ ERROR: Tesseract installation failed"
        exit 1
    fi
else
    echo "✓ Tesseract OCR found"
    tesseract --version | head -n 1
fi

# Add Homebrew to PATH for macOS if needed
if [[ "$OSTYPE" == "darwin"* ]]; then
    if [ -d "/opt/homebrew/bin" ]; then
        export PATH="/opt/homebrew/bin:$PATH"
    fi
fi

# Check if MongoDB is running
echo "Checking MongoDB..."
if ! pgrep -x mongod > /dev/null; then
    echo "⚠ WARNING: MongoDB doesn't appear to be running!"
    echo "Please start MongoDB before running the server:"
    echo "  - Docker: docker run -d -p 27017:27017 mongo"
    echo "  - Or install MongoDB locally"
else
    echo "✓ MongoDB is running"
fi

echo ""
echo "============================================"
echo "Setup complete!"
echo "============================================"
echo ""
echo "To start the server:"
echo "  source venv/bin/activate"
echo "  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"
echo ""
echo "API Documentation will be available at:"
echo "  http://localhost:8000/docs"
echo ""
echo "To enable AI features:"
echo "  1. pip install torch torchvision realesrgan basicsr"
echo "  2. Update .env: ENABLE_AI_FEATURES=true"
echo ""
