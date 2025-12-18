#!/bin/bash
echo "⚡ Enabling Fast Mode for Maximum Performance..."
echo ""

# Check if .env exists
if [ ! -f .env ]; then
    echo "Creating .env file..."
    cat > .env << 'ENVEOF'
# Performance Settings
WHISPER_MODEL=tiny
WHISPER_FAST_MODE=true
SUMMARIZATION_MODEL=sshleifer/distilbart-cnn-12-6

# Server Configuration
HOST=0.0.0.0
PORT=8000
MAX_VIDEO_DURATION=3600
TEMP_DIR=./temp
CORS_ORIGINS=http://localhost:3000,http://localhost:5173
ENVEOF
    echo "✅ Created .env with fast mode settings"
else
    # Update existing .env
    if grep -q "WHISPER_MODEL" .env; then
        sed -i 's/^WHISPER_MODEL=.*/WHISPER_MODEL=tiny/' .env
    else
        echo "WHISPER_MODEL=tiny" >> .env
    fi
    
    if grep -q "WHISPER_FAST_MODE" .env; then
        sed -i 's/^WHISPER_FAST_MODE=.*/WHISPER_FAST_MODE=true/' .env
    else
        echo "WHISPER_FAST_MODE=true" >> .env
    fi
    
    echo "✅ Updated .env with fast mode settings"
fi

echo ""
echo "📋 Current settings:"
grep -E "WHISPER_MODEL|WHISPER_FAST_MODE" .env || echo "  (Settings added)"
echo ""
echo "🔄 Restart the backend to apply changes:"
echo "   pkill -f 'python.*main.py'"
echo "   cd backend && python main.py"
echo ""
echo "⚡ Fast mode will be 3-5x faster!"
