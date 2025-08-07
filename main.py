#!/usr/bin/env python3
"""
AI Agent Backend with OpenRouter API Integration
Author: AI Assistant
Description: Flask backend for AI chat interface with image support
"""

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import requests
import base64
import io
import json
import os
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# ===== CONFIGURATION SECTION =====
# You can easily modify these settings

# OpenRouter API Configuration
OPENROUTER_API_KEY = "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"  # Replace with your actual API key
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Model Configuration - Change this to use different models
MODEL_NAME = "openai/gpt-oss-20b:free"  # You can change this to any supported model

# Alternative model options (uncomment the one you want to use):
# MODEL_NAME = "meta-llama/llama-3.2-11b-vision-instruct:free"  # For vision support
# MODEL_NAME = "anthropic/claude-3.5-sonnet"  # Claude model
# MODEL_NAME = "openai/gpt-4o-mini"  # OpenAI model
# MODEL_NAME = "google/gemini-pro-1.5"  # Gemini model
# MODEL_NAME = "mistralai/mistral-7b-instruct:free"  # Mistral model

# Chat Configuration
MAX_CONVERSATION_HISTORY = 10  # Number of messages to keep in context
SYSTEM_PROMPT = """You are a helpful AI assistant. You provide accurate, concise, and friendly responses. 
If you receive an image, describe what you see and answer any questions about it."""

# ===== END CONFIGURATION SECTION =====

# Store conversation history (in production, use a database)
conversation_histories = {}

class OpenRouterAPI:
    def __init__(self, api_key, model_name):
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = OPENROUTER_BASE_URL
        
    def create_headers(self):
        """Create headers for OpenRouter API requests"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:5000",  # Optional
            "X-Title": "AI Agent Chat"  # Optional
        }
    
    def prepare_message_content(self, text, image_data=None):
        """Prepare message content with optional image"""
        if image_data and "vision" in self.model_name.lower():
            # For vision models, include image in content
            content = [
                {"type": "text", "text": text}
            ]
            if image_data:
                content.append({
                    "type": "image_url", 
                    "image_url": {"url": image_data}
                })
            return content
        else:
            # For text-only models, return just the text
            if image_data:
                text += "\n[Note: An image was uploaded, but this model doesn't support vision.]"
            return text
    
    def chat_completion(self, messages):
        """Send chat completion request to OpenRouter"""
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": 1000,
            "temperature": 0.7,
            "top_p": 0.9,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "stream": False
        }
        
        try:
            response = requests.post(
                url, 
                headers=self.create_headers(), 
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                return data['choices'][0]['message']['content']
            else:
                error_msg = f"API Error {response.status_code}: {response.text}"
                logger.error(error_msg)
                return f"Sorry, I encountered an error: {error_msg}"
                
        except requests.exceptions.RequestException as e:
            error_msg = f"Request failed: {str(e)}"
            logger.error(error_msg)
            return f"Sorry, I couldn't connect to the AI service: {error_msg}"
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            logger.error(error_msg)
            return f"An unexpected error occurred: {error_msg}"

# Initialize OpenRouter API client
openrouter_client = OpenRouterAPI(OPENROUTER_API_KEY, MODEL_NAME)

def get_conversation_history(session_id):
    """Get conversation history for a session"""
    if session_id not in conversation_histories:
        conversation_histories[session_id] = []
    return conversation_histories[session_id]

def add_to_conversation_history(session_id, role, content):
    """Add message to conversation history"""
    history = get_conversation_history(session_id)
    history.append({"role": role, "content": content})
    
    # Keep only the last MAX_CONVERSATION_HISTORY messages
    if len(history) > MAX_CONVERSATION_HISTORY:
        history.pop(0)

def process_image(image_data):
    """Process uploaded image"""
    try:
        # Image data comes as data:image/jpeg;base64,... format
        if image_data.startswith('data:image'):
            return image_data
        else:
            return f"data:image/jpeg;base64,{image_data}"
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        return None

@app.route('/')
def index():
    """Serve the HTML interface"""
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Agent Chat</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .chat-container {
            width: 90%;
            max-width: 800px;
            height: 600px;
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(20px);
            border-radius: 20px;
            box-shadow: 0 25px 45px rgba(0, 0, 0, 0.1);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            animation: slideUp 0.6s ease-out;
        }

        @keyframes slideUp {
            from {
                opacity: 0;
                transform: translateY(30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .chat-header {
            background: linear-gradient(135deg, #4285f4, #34a853, #ea4335, #fbbc05);
            color: white;
            padding: 20px;
            text-align: center;
            font-size: 20px;
            font-weight: 600;
        }

        .chat-messages {
            flex: 1;
            padding: 20px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 15px;
        }

        .message {
            max-width: 70%;
            padding: 12px 18px;
            border-radius: 18px;
            word-wrap: break-word;
            animation: fadeIn 0.3s ease-out;
        }

        @keyframes fadeIn {
            from {
                opacity: 0;
                transform: translateY(10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .user-message {
            background: linear-gradient(135deg, #4285f4, #34a853);
            color: white;
            align-self: flex-end;
            border-bottom-right-radius: 4px;
        }

        .ai-message {
            background: #f1f3f4;
            color: #333;
            align-self: flex-start;
            border-bottom-left-radius: 4px;
            border: 1px solid #e8eaed;
        }

        .chat-input-container {
            padding: 20px;
            background: white;
            border-top: 1px solid #e8eaed;
            display: flex;
            gap: 10px;
            align-items: center;
        }

        .file-input-wrapper {
            position: relative;
            display: flex;
            align-items: center;
        }

        .file-input {
            display: none;
        }

        .file-upload-btn {
            width: 40px;
            height: 40px;
            border-radius: 50%;
            background: linear-gradient(135deg, #4285f4, #34a853);
            color: white;
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            transition: all 0.3s ease;
        }

        .file-upload-btn:hover {
            transform: scale(1.1);
            box-shadow: 0 5px 15px rgba(66, 133, 244, 0.4);
        }

        .chat-input {
            flex: 1;
            padding: 12px 18px;
            border: 2px solid #e8eaed;
            border-radius: 25px;
            outline: none;
            font-size: 14px;
            transition: all 0.3s ease;
        }

        .chat-input:focus {
            border-color: #4285f4;
            box-shadow: 0 0 0 3px rgba(66, 133, 244, 0.1);
        }

        .send-btn {
            width: 40px;
            height: 40px;
            border-radius: 50%;
            background: linear-gradient(135deg, #4285f4, #34a853);
            color: white;
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 16px;
            transition: all 0.3s ease;
        }

        .send-btn:hover {
            transform: scale(1.1);
            box-shadow: 0 5px 15px rgba(66, 133, 244, 0.4);
        }

        .send-btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }

        .loading {
            display: flex;
            gap: 4px;
            padding: 12px 18px;
        }

        .dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #4285f4;
            animation: pulse 1.4s ease-in-out infinite both;
        }

        .dot:nth-child(1) { animation-delay: -0.32s; }
        .dot:nth-child(2) { animation-delay: -0.16s; }
        .dot:nth-child(3) { animation-delay: 0; }

        @keyframes pulse {
            0%, 80%, 100% {
                transform: scale(0.6);
                opacity: 0.5;
            }
            40% {
                transform: scale(1);
                opacity: 1;
            }
        }

        .image-preview {
            max-width: 200px;
            max-height: 200px;
            border-radius: 10px;
            margin-top: 10px;
        }

        .floating-icon {
            position: fixed;
            bottom: 30px;
            right: 30px;
            width: 60px;
            height: 60px;
            border-radius: 50%;
            background: linear-gradient(135deg, #4285f4, #34a853, #ea4335, #fbbc05);
            color: white;
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
            transition: all 0.3s ease;
            z-index: 1000;
        }

        .floating-icon:hover {
            transform: scale(1.1);
            box-shadow: 0 15px 40px rgba(0, 0, 0, 0.4);
        }

        .chat-container.minimized {
            display: none;
        }

        @media (max-width: 768px) {
            .chat-container {
                width: 95%;
                height: 80vh;
                margin: 10px;
            }
            
            .message {
                max-width: 85%;
            }
        }
    </style>
</head>
<body>
    <div class="chat-container" id="chatContainer">
        <div class="chat-header">
            🤖 AI Agent Chat
        </div>
        <div class="chat-messages" id="chatMessages">
            <div class="message ai-message">
                Hello! I'm your AI assistant. How can I help you today?
            </div>
        </div>
        <div class="chat-input-container">
            <div class="file-input-wrapper">
                <input type="file" id="fileInput" class="file-input" accept="image/*">
                <button class="file-upload-btn" onclick="document.getElementById('fileInput').click()">
                    +
                </button>
            </div>
            <input type="text" id="chatInput" class="chat-input" placeholder="Type your message..." maxlength="1000">
            <button class="send-btn" id="sendBtn" onclick="sendMessage()">
                ➤
            </button>
        </div>
    </div>

    <button class="floating-icon" id="floatingIcon" onclick="toggleChat()" style="display: none;">
        💬
    </button>

    <script>
        let isMinimized = false;
        let selectedImage = null;

        document.getElementById('fileInput').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file && file.type.startsWith('image/')) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    selectedImage = e.target.result;
                    showImagePreview(selectedImage);
                };
                reader.readAsDataURL(file);
            }
        });

        function showImagePreview(imageSrc) {
            const messagesDiv = document.getElementById('chatMessages');
            const imagePreview = document.createElement('div');
            imagePreview.className = 'message user-message';
            imagePreview.innerHTML = `
                <img src="${imageSrc}" alt="Uploaded image" class="image-preview">
                <div style="margin-top: 8px; font-size: 12px; opacity: 0.8;">Image uploaded</div>
            `;
            messagesDiv.appendChild(imagePreview);
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
        }

        function toggleChat() {
            const chatContainer = document.getElementById('chatContainer');
            const floatingIcon = document.getElementById('floatingIcon');
            
            isMinimized = !isMinimized;
            
            if (isMinimized) {
                chatContainer.classList.add('minimized');
                floatingIcon.style.display = 'flex';
            } else {
                chatContainer.classList.remove('minimized');
                floatingIcon.style.display = 'none';
            }
        }

        function addMessage(message, isUser = false, isImage = false) {
            const messagesDiv = document.getElementById('chatMessages');
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${isUser ? 'user-message' : 'ai-message'}`;
            
            if (isImage) {
                messageDiv.innerHTML = `<img src="${message}" alt="Image" class="image-preview">`;
            } else {
                messageDiv.textContent = message;
            }
            
            messagesDiv.appendChild(messageDiv);
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
        }

        function addLoadingMessage() {
            const messagesDiv = document.getElementById('chatMessages');
            const loadingDiv = document.createElement('div');
            loadingDiv.className = 'message ai-message loading';
            loadingDiv.id = 'loadingMessage';
            loadingDiv.innerHTML = `
                <div class="dot"></div>
                <div class="dot"></div>
                <div class="dot"></div>
            `;
            messagesDiv.appendChild(loadingDiv);
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
        }

        function removeLoadingMessage() {
            const loadingMsg = document.getElementById('loadingMessage');
            if (loadingMsg) {
                loadingMsg.remove();
            }
        }

        async function sendMessage() {
            const input = document.getElementById('chatInput');
            const message = input.value.trim();
            
            if (!message && !selectedImage) return;
            
            const sendBtn = document.getElementById('sendBtn');
            sendBtn.disabled = true;
            
            if (message) {
                addMessage(message, true);
            }
            
            input.value = '';
            addLoadingMessage();
            
            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        message: message,
                        image: selectedImage
                    }),
                });
                
                const data = await response.json();
                removeLoadingMessage();
                
                if (data.error) {
                    addMessage(`Error: ${data.error}`, false);
                } else {
                    addMessage(data.response, false);
                }
                
            } catch (error) {
                removeLoadingMessage();
                addMessage('Sorry, there was an error connecting to the AI service.', false);
                console.error('Error:', error);
            }
            
            selectedImage = null;
            sendBtn.disabled = false;
            input.focus();
        }

        document.getElementById('chatInput').addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                sendMessage();
            }
        });

        window.onload = function() {
            document.getElementById('chatInput').focus();
        };

        let inactivityTimer;
        function resetInactivityTimer() {
            clearTimeout(inactivityTimer);
            inactivityTimer = setTimeout(() => {
                if (!isMinimized) {
                    toggleChat();
                }
            }, 30000);
        }

        document.addEventListener('mousemove', resetInactivityTimer);
        document.addEventListener('keypress', resetInactivityTimer);
        resetInactivityTimer();
    </script>
</body>
</html>"""
    return html_content

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat requests"""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        image_data = data.get('image')
        
        # Get session ID (you might want to implement proper session management)
        session_id = request.remote_addr  # Simple session identification
        
        if not user_message and not image_data:
            return jsonify({'error': 'No message or image provided'}), 400
        
        # Process image if provided
        processed_image = None
        if image_data:
            processed_image = process_image(image_data)
        
        # Prepare the user message content
        user_content = openrouter_client.prepare_message_content(
            user_message or "What do you see in this image?", 
            processed_image
        )
        
        # Get conversation history
        history = get_conversation_history(session_id)
        
        # Build messages for API
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_content})
        
        # Get AI response
        ai_response = openrouter_client.chat_completion(messages)
        
        # Add to conversation history
        add_to_conversation_history(session_id, "user", user_message or "[Image uploaded]")
        add_to_conversation_history(session_id, "assistant", ai_response)
        
        logger.info(f"Chat request processed successfully for session: {session_id}")
        
        return jsonify({
            'response': ai_response,
            'model': MODEL_NAME,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        error_msg = f"Server error: {str(e)}"
        logger.error(error_msg)
        return jsonify({'error': error_msg}), 500

@app.route('/config', methods=['GET'])
def get_config():
    """Get current configuration"""
    return jsonify({
        'model': MODEL_NAME,
        'max_history': MAX_CONVERSATION_HISTORY,
        'system_prompt': SYSTEM_PROMPT
    })

@app.route('/models', methods=['GET'])
def list_models():
    """List available models (for reference)"""
    models = [
        "meta-llama/llama-3.1-8b-instruct:free",
        "meta-llama/llama-3.2-11b-vision-instruct:free",
        "anthropic/claude-3.5-sonnet",
        "openai/gpt-4o-mini",
        "google/gemini-pro-1.5",
        "mistralai/mistral-7b-instruct:free",
        "openai/gpt-3.5-turbo",
        "anthropic/claude-3-haiku",
    ]
    return jsonify({
        'current_model': MODEL_NAME,
        'available_models': models,
        'note': 'Change MODEL_NAME in Python code to switch models'
    })

@app.route('/clear', methods=['POST'])
def clear_conversation():
    """Clear conversation history"""
    session_id = request.remote_addr
    if session_id in conversation_histories:
        del conversation_histories[session_id]
    return jsonify({'message': 'Conversation history cleared'})

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("🤖 AI AGENT CHAT SERVER")
    print("=" * 60)
    print(f"📋 Current Model: {MODEL_NAME}")
    print(f"🔑 API Key Status: {'✅ Set' if OPENROUTER_API_KEY != 'your-openrouter-api-key-here' else '❌ Not Set'}")
    print(f"🌐 Server URL: http://localhost:5000")
    print("=" * 60)
    print()
    
    if OPENROUTER_API_KEY == "your-openrouter-api-key-here":
        print("⚠️  WARNING: Please set your OpenRouter API key in the OPENROUTER_API_KEY variable")
        print("   You can get an API key from: https://openrouter.ai/")
        print()
    
    print("📝 CONFIGURATION INSTRUCTIONS:")
    print("1. Set your OpenRouter API key in the OPENROUTER_API_KEY variable")
    print("2. Modify MODEL_NAME to change the AI model")
    print("3. Save the HTML content as 'ai_chat_interface.html' in the same directory")
    print("4. Install dependencies: pip install flask flask-cors requests")
    print()
    print("🚀 Starting server...")
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Error starting server: {e}")