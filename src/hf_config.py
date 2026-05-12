""
RNP Hugging Face Configuration
Secure token management for free model inference
"""

import os
from pathlib import Path
from typing import Optional

class HuggingFaceConfig:
    """Secure configuration for Hugging Face token access"""
    
    def __init__(self):
        self.token = self._load_token()
    
    def _load_token(self) -> str:
        """Load token from environment or .env file"""
        # Try environment variable first
        token = os.getenv('HUGGINGFACE_TOKEN')
        if token:
            return token
        
        # Try .env.local file
        env_file = Path('.env.local')
        if env_file.exists():
            with open(env_file, 'r') as f:
                for line in f:
                    if line.startswith('HUGGINGFACE_TOKEN='):
                        return line.split('=', 1)[1].strip()
        
        raise ValueError("Hugging Face token not found! Set HUGGINGFACE_TOKEN environment variable or add to .env.local")
    
    @property
    def client_token(self) -> str:
        """Get token for Hugging Face client"""
        return self.token
    
    # Model configurations for RNP debate agents
    CONSERVATIVE_MODEL = "TeichAI/Qwen3-14B-Claude-4.5-Opus-High-Reasoning-Distill"
    LIBERAL_MODEL = "CohereLabs/command-a-reasoning-08-2025"
    TIEBREAKER_MODEL = "unsloth/Phi-4-mini-reasoning-GGUF"
    
    # Inference settings
    MAX_TOKENS = 500
    TEMPERATURE = 0.7
    TIMEOUT = 30
    
    # Rate limiting for free tier
    REQUESTS_PER_MINUTE = 25
    BATCH_SIZE = 3

# Global config instance
hf_config = HuggingFaceConfig()

# Usage example:
# from config import hf_config
# token = hf_config.client_token
