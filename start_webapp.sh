#!/bin/bash

echo "╔════════════════════════════════════════════════════════════════════════════╗"
echo "║                                                                            ║"
echo "║          OCR PREPROCESSING WEB APPLICATION                                 ║"
echo "║                                                                            ║"
echo "╚════════════════════════════════════════════════════════════════════════════╝"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "Please run ./setup.sh first"
    exit 1
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Add Homebrew to PATH for macOS (for Tesseract)
if [[ "$OSTYPE" == "darwin"* ]]; then
    if [ -d "/opt/homebrew/bin" ]; then
        export PATH="/opt/homebrew/bin:$PATH"
    fi
fi

# Check if Tesseract is installed
echo "🔍 Checking Tesseract OCR..."
if ! command -v tesseract &> /dev/null; then
    echo "❌ Tesseract OCR not found!"
    echo "Please run ./setup.sh first to install Tesseract"
    exit 1
else
    echo "✅ Tesseract OCR found ($(tesseract --version 2>&1 | head -n 1))"
fi

# Check if MongoDB is running
echo "🔍 Checking MongoDB connection..."
if ! python3 -c "from pymongo import MongoClient; MongoClient('mongodb://localhost:27017', serverSelectionTimeoutMS=2000).admin.command('ping')" 2>/dev/null; then
    echo "⚠️  WARNING: Cannot connect to MongoDB!"
    echo ""
    echo "Please start MongoDB first:"
    echo "  Option 1 (Docker): docker run -d -p 27017:27017 --name mongo mongo:latest"
    echo "  Option 2 (Local):  brew services start mongodb-community"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "✅ MongoDB is running"
fi

# Check if .env exists
if [ ! -f ".env" ]; then
    echo "📝 Creating .env from .env.example..."
    cp .env.example .env
fi

# Create necessary directories
echo "📁 Creating storage directories..."
mkdir -p storage/uploads
mkdir -p storage/processed

echo ""
echo "╔════════════════════════════════════════════════════════════════════════════╗"
echo "║                        STARTING WEB SERVER                                 ║"
echo "╚════════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "🚀 Starting FastAPI server..."
echo ""
echo "📍 Web Application: http://localhost:8000"
echo "📍 API Documentation: http://localhost:8000/docs"
echo "📍 Alternative Docs: http://localhost:8000/redoc"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""
echo "════════════════════════════════════════════════════════════════════════════"
echo ""

# Start the server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
