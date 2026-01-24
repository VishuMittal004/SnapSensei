import tkinter as tk
from tkinter import ttk, font as tkfont, messagebox
import cv2
from PIL import Image, ImageTk
import os
import sys
import subprocess
import platform
import json
import requests
import threading
from flask import Flask, jsonify
from typing import List, Dict, Any, Optional

# Minimal Flask app
def create_flask_app():
    app = Flask(__name__)
    
    @app.route('/api/health', methods=['GET'])
    def health_check():
        return jsonify({"status": "healthy", "app": "Snap-Sensei"})
    
    return app

class WelcomeScreen:
    def __init__(self, root):
        self.root = root
        self.root.title("Snap-Sensei")
        self.root.geometry("1000x700")
        self.root.configure(bg='#121212')
        
        # Chat messages and API configuration
        self.messages = []
        self.api_key = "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"
        self.model = "openai/gpt-oss-20b:free"  # Using the specified model
        
        # Start Flask server in a separate thread
        self.start_flask_server()
        
    def start_flask_server(self):
        """Start Flask server in a separate thread"""
        def run_flask():
            app = create_flask_app()
            app.run(port=5000, debug=False, use_reloader=False)
            
        flask_thread = threading.Thread(target=run_flask, daemon=True)
        flask_thread.start()
        print("Flask server started at http://127.0.0.1:5000")
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
        
        # Set up headers for API requests
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/yourusername/ai-vision-assistant",
            "X-Title": "Snap-Sensei"
        }
        
        # Set window to full screen
        self.root.state('zoomed')
        
        # Custom fonts
        self.title_font = tkfont.Font(family="Helvetica", size=32, weight="bold")
        self.button_font = tkfont.Font(family="Helvetica", size=14, weight="bold")
        self.lang_font = tkfont.Font(family="Helvetica", size=12)
        
        # Colors
        self.bg_color = '#121212'
        self.accent_color = '#00FFD1'  # Teal
        self.button_bg = '#1E1E1E'
        self.button_fg = 'white'
        
        # Text strings (English only)
        self.texts = {
            'welcome': 'Welcome to Snap-Sensei',
            'start_camera': 'Start Camera',
            'chat': 'Chat with Assistant',
            'exit': 'Exit'
        }
        
        # Create UI
        self.setup_ui()
    
    def setup_ui(self):
        # Main container with padding
        self.main_frame = tk.Frame(self.root, bg=self.bg_color)
        self.main_frame.pack(expand=True, fill='both', padx=50, pady=50)
        
        # Chat frame (initially hidden)
        self.chat_frame = tk.Frame(self.root, bg=self.bg_color)
        
        # Chat history
        self.chat_history = tk.Text(
            self.chat_frame,
            wrap=tk.WORD,
            width=70,
            height=20,
            bg='#1E1E1E',
            fg='white',
            font=('Helvetica', 12),
            padx=10,
            pady=10,
            state='disabled'
        )
        self.chat_history.pack(padx=20, pady=(20, 10), fill='both', expand=True)
        
        # Input frame
        input_frame = tk.Frame(self.chat_frame, bg=self.bg_color)
        input_frame.pack(fill='x', padx=20, pady=(0, 20))
        
        # Message entry
        self.message_entry = tk.Entry(
            input_frame,
            font=('Helvetica', 12),
            bg='#2D2D2D',
            fg='white',
            insertbackground='white',
            relief='flat'
        )
        self.message_entry.pack(side='left', fill='x', expand=True, padx=(0, 10))
        self.message_entry.bind('<Return>', self._send_message)
        
        # Send button
        self.send_btn = tk.Button(
            input_frame,
            text='Send',
            font=self.button_font,
            bg=self.accent_color,
            fg='black',
            activebackground='#00CCAA',
            activeforeground='black',
            relief='flat',
            command=self._send_message
        )
        self.send_btn.pack(side='right')
        
        # Back button (initially hidden)
        self.back_btn = tk.Button(
            self.chat_frame,
            text='← Back',
            font=self.button_font,
            bg=self.button_bg,
            fg='white',
            activebackground='#333333',
            activeforeground='white',
            relief='flat',
            command=self._show_welcome
        )
        self.back_btn.pack(side='bottom', pady=10)
        
        # Welcome label
        self.welcome_label = tk.Label(
            self.main_frame,
            text=self.texts['welcome'],
            font=self.title_font,
            fg=self.accent_color,
            bg=self.bg_color,
            pady=30
        )
        self.welcome_label.pack(pady=(50, 20))
        
        # Button frame
        button_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        button_frame.pack(pady=40, expand=True)
        
        # Start Camera Button
        self.camera_btn = tk.Button(
            button_frame,
            text=self.texts['start_camera'],
            font=self.button_font,
            bg=self.button_bg,
            fg=self.accent_color,
            activebackground='#2A2A2A',
            activeforeground=self.accent_color,
            bd=0,
            padx=40,
            pady=15,
            command=self.start_camera,
            relief=tk.FLAT,
            cursor="hand2"
        )
        self.camera_btn.pack(pady=15, fill='x')
        
        # Chat Button
        self.chat_btn = tk.Button(
            button_frame,
            text=self.texts['chat'],
            font=self.button_font,
            bg=self.button_bg,
            fg=self.button_fg,
            activebackground='#333333',
            activeforeground='white',
            relief='flat',
            width=20,
            height=2,
            command=self._show_chat
        )
        self.chat_btn.pack(pady=10)
        
        # Spacer for better layout
        tk.Frame(self.main_frame, bg=self.bg_color, height=30).pack()
        # Exit button
        exit_btn = tk.Button(
            self.main_frame,
            text=self.texts['exit'],
            font=self.lang_font,
            bg='#FF3B30',
            fg='white',
            activebackground='#D32F2F',
            activeforeground='white',
            bd=0,
            padx=20,
            pady=8,
            command=self.root.destroy,
            relief=tk.FLAT,
            cursor="hand2"
        )
        exit_btn.pack(pady=(40, 0))
        
        
    
    
    
    def _get_language_prompt(self) -> str:
        """Get the system prompt in English"""
        return "You are a helpful AI assistant. Respond in English only."
    
    def _get_welcome_message(self) -> str:
        """Get welcome message in English"""
        return "Hello! I'm your AI assistant. How can I help you today?"
    
    def _show_chat(self):
        """Show the chat interface"""
        self.main_frame.pack_forget()
        self.chat_frame.pack(expand=True, fill='both', padx=50, pady=50)
        self.back_btn.pack(side='bottom', pady=10)
        self.message_entry.focus_set()
        
        # Add welcome message if chat is empty
        if not self.messages:
            welcome_msg = self._get_welcome_message()
            self._add_message("AI", welcome_msg)
            # Set system message with language instruction
            self.messages = [
                {
                    "role": "system",
                    "content": self._get_language_prompt()
                },
                {
                    "role": "assistant",
                    "content": welcome_msg
                }
            ]
    
    def _show_welcome(self):
        """Return to the welcome screen"""
        self.chat_frame.pack_forget()
        self.main_frame.pack(expand=True, fill='both', padx=50, pady=50)
    
    def _add_message(self, sender, message):
        """Add a message to the chat history"""
        self.chat_history.config(state='normal')
        
        # If the last message was from the same sender, append to it
        if self.messages and self.messages[-1]["role"] == ("assistant" if sender == "AI" else "user"):
            # Remove the last newline to append to the same message
            if self.chat_history.get('end-3c', 'end-1c') == '\n':
                self.chat_history.delete('end-3c', 'end-1c')
            self.chat_history.insert('end', f"\n{message}")
        else:
            # Add sender name with different color
            if sender == 'AI':
                self.chat_history.insert('end', f"{sender}: ", 'ai_name')
                self.chat_history.tag_config('ai_name', foreground=self.accent_color, font=('Helvetica', 12, 'bold'))
                
                # Add to messages list if it's an AI response
                if message != "Thinking...":  # Don't add typing indicator to history
                    self.messages.append({"role": "assistant", "content": message})
            else:
                self.chat_history.insert('end', f"{sender}: ", 'user_name')
                self.chat_history.tag_config('user_name', foreground='#4CAF50', font=('Helvetica', 12, 'bold'))
            
            # Add message
            self.chat_history.insert('end', f"{message}")
        
        self.chat_history.insert('end', '\n\n')
        self.chat_history.see('end')
        self.chat_history.config(state='disabled')
    
    def _send_message(self, event=None):
        """Send a message and get a response from OpenRouter"""
        message = self.message_entry.get().strip()
        if not message:
            return
            
        # Add user message to chat
        self._add_message("You", message)
        self.message_entry.delete(0, 'end')
        
        # Prepare messages for the API
        if not self.messages:
            # If first message, add system message with language instruction
            self.messages = [{
                "role": "system",
                "content": self._get_language_prompt()
            }]
        
        # Add user message to conversation history
        self.messages.append({"role": "user", "content": message})
        
        # Disable input while waiting for response
        self._disable_input()
        
        # Show typing indicator
        self._add_message("AI", "Thinking...")
        
        # Get AI response
        self._process_ai_response(self.messages)
    
    def _load_api_key(self) -> str:
        """Load OpenRouter API key from file or use the hardcoded one"""
        # Try to load from file first
        try:
            key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'openrouter_key.txt')
            if os.path.exists(key_file):
                with open(key_file, 'r') as f:
                    return f.read().strip()
        except Exception as e:
            print(f"Error loading API key: {e}")
        
        # Fall back to hardcoded key
        return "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"
    
    async def _get_ai_response(self, messages: List[Dict[str, str]]) -> str:
        """Get response from OpenRouter API"""
        if not self.api_key:
            return "Error: No API key configured. Please check your setup."
        
        try:
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 1000
            }
            
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content'].strip()
            else:
                return f"Error: {response.status_code} - {response.text}"
                
        except Exception as e:
            return f"Error getting AI response: {str(e)}"
    
    def _process_ai_response(self, messages: List[Dict[str, str]]):
        """Process AI response in a separate thread"""
        import asyncio
        
        def run_async():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                response = loop.run_until_complete(self._get_ai_response(messages))
                self.root.after(0, self._add_message, "AI", response)
            except Exception as e:
                self.root.after(0, self._add_message, "AI", f"Error: {str(e)}")
            finally:
                loop.close()
                self.root.after(0, self._enable_input)
        
        # Start the async task in a new thread
        import threading
        thread = threading.Thread(target=run_async, daemon=True)
        thread.start()
    
    def _enable_input(self):
        """Re-enable input after getting a response"""
        self.message_entry.config(state='normal')
        self.send_btn.config(state='normal')
        self.chat_btn.config(state='normal')
        self.camera_btn.config(state='normal')
    
    def _disable_input(self):
        """Disable input while waiting for a response"""
        self.message_entry.config(state='disabled')
        self.send_btn.config(state='disabled')
        self.chat_btn.config(state='disabled')
        self.camera_btn.config(state='disabled')
    
    def start_camera(self):
        try:
            # Close the welcome window
            self.root.destroy()
            
            # Determine the correct Python command based on the platform
            python_cmd = 'python' if platform.system() == 'Windows' else 'python3'
            
            # Run phase1_fullscreen.py as a separate process
            script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'phase1_fullscreen.py')
            subprocess.Popen([python_cmd, script_path])
            
            # Exit the current process
            sys.exit(0)
            
        except Exception as e:
            # If there's an error, show error message and restart the welcome screen
            error_msg = f"Error starting camera: {str(e)}"
            print(error_msg)
            
            # Recreate the welcome screen
            root = tk.Tk()
            app = WelcomeScreen(root)
            app.show_message(error_msg)
            root.mainloop()
    
    def open_chat(self):
        # Placeholder for chat functionality
        print(f"Opening chat in {self.current_lang}...")
        self.show_message("Chat feature coming soon!")
    
    def show_message(self, message):
        # Show a temporary message
        msg_window = tk.Toplevel(self.root)
        msg_window.title("Message")
        msg_window.geometry("300x100")
        msg_window.configure(bg='#1E1E1E')
        
        # Center the message window
        window_width = 300
        window_height = 100
        screen_width = msg_window.winfo_screenwidth()
        screen_height = msg_window.winfo_screenheight()
        x = (screen_width // 2) - (window_width // 2)
        y = (screen_height // 2) - (window_height // 2)
        msg_window.geometry(f"{window_width}x{window_height}+{x}+{y}")
        
        # Add message
        msg_label = tk.Label(
            msg_window,
            text=message,
            font=self.button_font,
            fg='white',
            bg='#1E1E1E',
            pady=20
        )
        msg_label.pack(expand=True)
        
        # Auto-close after 2 seconds
        msg_window.after(2000, msg_window.destroy)

def main():
    root = tk.Tk()
    # Set minimum window size
    root.minsize(1000, 700)
    # Make sure window is focused
    root.focus_force()
    # Make sure window is on top
    root.lift()
    root.attributes('-topmost', True)
    root.after_idle(root.attributes, '-topmost', False)
    app = WelcomeScreen(root)
    root.mainloop()

if __name__ == "__main__":
    main()
