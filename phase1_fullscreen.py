# AI Object Recognition System - Phase 1
"""
Phase 1 AI Object Recognition System - Full Screen Version
Simple: Detect → Lock → Generate Info → Cycle
"""

import cv2
import numpy as np
import time
import json
import os
import requests
import threading
import asyncio
import speech_recognition as sr
import pyttsx3
from typing import Dict, List, Any, Optional, Tuple
from ultralytics import YOLO
import torch

class FullScreenDetector:
    """Simple full-screen object detector with core features"""
    
    
    def __init__(self, language: str = 'English'):
        """Initialize the detector
        
        Args:
            language: The language for object descriptions (English, Hindi, Marathi, Tamil, Punjabi)
        """
        print("🚀 Starting Full Screen AI Object Recognition...")
        
        # Initialize language
        self.language = language
        
        # Detection settings
        self.confidence_threshold = 0.5
        self.nms_threshold = 0.4
        self.max_detections = 50
        
        # Initialize speech recognition
        self.recognizer = sr.Recognizer()
        self.mic_active = False
        
        # Initialize text-to-speech engine
        self.tts_engine = None
        try:
            self.tts_engine = pyttsx3.init()
            # Set properties for better speech
            self.tts_engine.setProperty('rate', 150)  # Speed of speech
            self.tts_engine.setProperty('volume', 1.0)  # Volume (0.0 to 1.0)
            print("✅ Text-to-speech engine initialized")
        except Exception as e:
            print(f"⚠️ Could not initialize text-to-speech engine: {e}")
        
        
        # API Configuration
        self.api_key = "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"
        self.model = "openai/gpt-oss-20b:free"  # Using the specified model
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/yourusername/ai-vision-assistant",
            "X-Title": "AI Vision Assistant"
        }
        
        # Target system
        self.locked_target = None
        self.target_index = 0
        self.info_cycle_index = 0
        self.info_cycle_timer = 0
        self.info_cycle_interval = 2.0  # seconds
        self.ai_descriptions = {}  # Cache for AI-generated descriptions
        self._ai_fetch_in_progress = False  # Track if fetch is in progress
        
        # Initialize components
        self._initialize_yolo()
        self._initialize_knowledge_base()
        
        # Performance
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        print("✅ System Ready!")
    
    def _initialize_yolo(self):
        """Initialize YOLO model"""
        try:
            # Try different models
            model_paths = ["yolov8n.pt", "yolov8s.pt", "yolov8l.pt"]
            
            self.model = None
            for model_path in model_paths:
                if os.path.exists(model_path):
                    print(f"🔄 Loading: {model_path}")
                    self.model = YOLO(model_path, verbose=False)
                    break
            
            if self.model is None:
                print("📥 Downloading YOLOv8n...")
                self.model = YOLO('yolov8n.pt', verbose=False)
            
            # Force GPU usage if available, with fallback to CPU
            if torch.cuda.is_available():
                self.device = "cuda"
                print(f"🚀 CUDA detected: {torch.cuda.device_count()} GPU(s) available")
                print(f"🎯 GPU: {torch.cuda.get_device_name(0)}")
            else:
                # Try to force CUDA anyway (sometimes detection fails but CUDA works)
                try:
                    self.device = "cuda"
                    # Test if CUDA actually works
                    test_tensor = torch.tensor([1.0]).cuda()
                    print(f"🚀 CUDA forced: GPU acceleration enabled")
                    print(f"🎯 GPU: {torch.cuda.get_device_name(0)}")
                except:
                    self.device = "cpu"
                    print(f"⚠️ CUDA not available, using CPU")
            
            self.model.to(self.device)
            
            # Additional GPU optimizations
            if self.device == "cuda":
                torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
                torch.backends.cudnn.deterministic = False  # Allow non-deterministic algorithms for speed
                print(f"⚡ GPU optimizations enabled")
            
            print(f"🖥️ Device: {self.device}")
            
        except Exception as e:
            print(f"❌ YOLO Error: {e}")
            raise
    
    def _initialize_knowledge_base(self):
        """Load knowledge base with fallback to default if file not found"""
        default_kb = {
            "person": {
                "description": "A human being",
                "details": [
                    "Humans are intelligent beings capable of complex thought and emotion.",
                    "Humans have a highly developed brain and are known for their intelligence.",
                    "The human body has two arms, two legs, and an upright posture."
                ]
            },
            "car": {
                "description": "A wheeled motor vehicle used for transportation",
                "details": [
                    "Cars typically have four wheels and can carry a small number of people.",
                    "Most cars are powered by internal combustion engines or electric motors.",
                    "Cars are a major mode of transportation worldwide."
                ]
            },
            # Add more default objects as needed
        }
        
        try:
            if os.path.exists('phase1_knowledge_base.json'):
                with open('phase1_knowledge_base.json', 'r', encoding='utf-8') as f:
                    self.knowledge_base = json.load(f)
                print(f"📚 Loaded {len(self.knowledge_base)} objects from knowledge base")
            else:
                print("⚠️ No knowledge base found, using default")
                self.knowledge_base = default_kb
                
            # Add AI description placeholders
            for obj in self.knowledge_base:
                if 'ai_description' not in self.knowledge_base[obj]:
                    self.knowledge_base[obj]['ai_description'] = {}
                    
        except Exception as e:
            print(f"❌ Knowledge base error: {e}, using default")
            self.knowledge_base = default_kb
    
    def detect_objects(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect all objects in frame"""
        try:
            with torch.no_grad():
                results = self.model(
                    frame, 
                    conf=self.confidence_threshold, 
                    iou=self.nms_threshold, 
                    max_det=self.max_detections,
                    verbose=False
                )
            
            detections = []
            if results and len(results) > 0:
                result = results[0]
                
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for i, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                        class_name = self.model.names[class_id]
                        # Map 'toothbrush' to 'pen'
                        if class_name == 'toothbrush':
                            class_name = 'pen'
                        if class_name == 'baseball bat':
                            class_name = 'pen'
                        x1, y1, x2, y2 = box.astype(int)
                        
                        detection = {
                            'id': i,
                            'class_name': class_name,
                            'confidence': float(conf),
                            'bbox': (x1, y1, x2, y2),
                            'center': ((x1 + x2) // 2, (y1 + y2) // 2)
                        }
                        
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"❌ Detection error: {e}")
            return []
    
    
    def lock_target(self, detections: List[Dict[str, Any]]) -> bool:
        """Lock onto target at current index"""
        if not detections:
            return False
        
        try:
            # If we already have a locked target, find its index in current detections
            if self.locked_target:
                # Find the current locked target in the new detections
                current_idx = next((i for i, d in enumerate(detections) 
                                 if d['id'] == self.locked_target.get('id')), -1)
                
                # If found, move to next target, otherwise start from 0
                if current_idx >= 0:
                    self.target_index = (current_idx + 1) % len(detections)
                else:
                    self.target_index = 0
            else:
                # If no target is locked, start from 0
                self.target_index = 0
            
            # Lock the new target
            self.locked_target = detections[self.target_index].copy()
            self.info_cycle_index = 0
            self.info_cycle_timer = time.time()
            
            # Get object info and speak it
            class_name = self.locked_target['class_name']
            print(f"🎯 Locked: {class_name} (ID: {self.locked_target['id']})")
            
            # Don't speak automatically anymore - only on 'T' key press
            print(f"🔒 Locked: {class_name} (ID: {self.locked_target['id']})")
            
            return True
            
        except Exception as e:
            print(f"❌ Lock error: {e}")
            return False
    
    def cycle_target(self, detections: List[Dict[str, Any]]) -> bool:
        """Cycle to next target (manual only)"""
        if not detections:
            return False
        
        try:
            self.target_index = (self.target_index + 1) % len(detections)
            return self.lock_target(detections)
            
        except Exception as e:
            print(f"❌ Cycle error: {e}")
            return False
    
    def speak_description(self, class_name: str):
        """Speak the description of the detected object
        
        Args:
            class_name: Name of the detected object class
        """
        if not self.tts_engine:
            print("⚠️ Text-to-speech engine not available")
            return
            
        print(f"🔊 Speaking description for: {class_name}")
            
        try:
            # Check for AI description in cache first
            cache_key = f"{class_name}_{self.language}"
            if cache_key in self.ai_descriptions and not self.ai_descriptions[cache_key].startswith("Error:"):
                # Use the cached AI description
                description = self.ai_descriptions[cache_key]
            else:
                # Fall back to basic info if no AI description is available
                info = self.generate_info(class_name)
                description = f"{class_name}. {info.get('summary', '')}"
            
            # Speak the description
            self.tts_engine.say(description)
            self.tts_engine.runAndWait()
            
        except Exception as e:
            print(f"❌ Error in text-to-speech: {e}")
    
    def clear_target(self):
        """Clear locked target"""
        if self.locked_target:
            print(f"🗑️ Cleared target: {self.locked_target['class_name']}")
            self.locked_target = None
            self.target_index = 0
            self.info_cycle_index = 0
    
    def cycle_info(self):
        """Cycle through information for locked target (manual only)"""
        if self.locked_target:
            self.info_cycle_index = (self.info_cycle_index + 1) % 3
            self.info_cycle_timer = time.time()
            print(f"� Cycled info for {self.locked_target['class_name']}: {self.info_cycle_index + 1}/3")
    
    def generate_info(self, class_name: str) -> Dict[str, Any]:
        """Generate information for locked target"""
        try:
            # Look up in knowledge base
            if class_name.lower() in self.knowledge_base:
                kb_data = self.knowledge_base[class_name.lower()]
                
                # Prepare facts list with fallbacks
                facts = []
                if 'material' in kb_data:
                    facts.append(f"Material: {kb_data['material']}")
                if 'usage' in kb_data:
                    facts.append(f"Usage: {kb_data['usage']}")
                if 'hazard' in kb_data:
                    facts.append(f"Safety: {kb_data['hazard']}")
                if 'distinguishing_features' in kb_data:
                    facts.append(f"Key features: {kb_data['distinguishing_features']}")
                
                # Add some generic facts if we don't have many
                if len(facts) < 3:
                    facts.extend([
                        f"Detected as: {class_name}",
                        f"Confidence: {self.locked_target.get('confidence', 0.0):.1%}",
                        f"Position: {self.locked_target.get('center', (0, 0))}"
                    ])
                
                info = {
                    'title': f"About {class_name.title()}",
                    'summary': kb_data.get('description', f"A {class_name}"),
                    'facts': facts,
                    'cycle_index': self.info_cycle_index
                }
            else:
                # Fallback info
                info = {
                    'title': f"Object: {class_name.title()}",
                    'summary': f"This is a {class_name}.",
                    'facts': [
                        f"Type: {class_name}",
                        f"Confidence: {self.locked_target.get('confidence', 0.0):.1%}",
                        f"Position: {self.locked_target.get('center', (0, 0))}",
                        "No additional information available in knowledge base."
                    ],
                    'cycle_index': self.info_cycle_index
                }
            
            return info
            
        except Exception as e:
            print(f"❌ Info generation error: {e}")
            return {
                'title': f"Error: {class_name}",
                'summary': "Unable to generate information",
                'facts': ["Error occurred", "Please try again"],
                'cycle_index': 0
            }
    
    def draw_ui(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """Draw simple UI on frame"""
        try:
            h, w = frame.shape[:2]
            
            # Draw all detections
            for i, detection in enumerate(detections):
                x1, y1, x2, y2 = detection['bbox']
                class_name = detection['class_name']
                confidence = detection['confidence']
                
                # Color based on lock status
                if self.locked_target and detection['id'] == self.locked_target['id']:
                    color = (0, 0, 255)  # Red for locked
                    thickness = 4
                else:
                    color = (0, 255, 0)  # Green for normal
                    thickness = 2
                
                # Draw bounding box with teal color (BGR: 128, 128, 0)
                teal_color = (128, 128, 0)  # Teal in BGR
                cv2.rectangle(frame, (x1, y1), (x2, y2), teal_color, thickness)
                
                # Draw clean label without dimensions
                label = f"{class_name}: {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                
                # Label background with teal color
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), teal_color, -1)
                
                # Label text
                cv2.putText(frame, label, (x1, y1 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw target info panel
            if self.locked_target:
                self._draw_info_panel(frame)
            
            # Draw controls
            self._draw_controls(frame)
            
            return frame
            
        except Exception as e:
            print(f"❌ UI error: {e}")
            return frame
    
    async def _get_ai_description(self, class_name: str) -> str:
        """Get AI-generated description for an object in the selected language"""
        try:
            print(f"🔍 Getting AI description for: {class_name} in {self.language}")
            
            # Special prompt for 'person' class
            if class_name.lower() == 'person':
                prompt = "Provide a general description of what a person is, focusing on the universal human qualities and characteristics. Keep it brief, informative, and respectful (2-3 sentences max)."
            else:
                prompt = f"Describe a {class_name} in {self.language}. Keep it brief and informative (2-3 sentences max)."
            print(f"📝 Prompt: {prompt}")
            
            # Prepare the API request
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/yourusername/ai-vision-assistant",
                "X-Title": "AI Vision Assistant"
            }
            
            payload = {
                "model": "openai/gpt-oss-20b:free",
                "messages": [
                    {"role": "system", "content": f"You are a helpful assistant that describes objects in {self.language}. Be concise and informative."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.7,
                "max_tokens": 800,
                "top_p": 1,
                "frequency_penalty": 0,
                "presence_penalty": 0
            }
            
            print("🌐 Sending request to OpenRouter API...")
            
            # Make the API request with timeout
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=15
            )
            
            print(f"📡 Response status: {response.status_code}")
            
            # Process the response
            if response.status_code == 200:
                result = response.json()
                print(f"📦 Response data: {json.dumps(result, indent=2)[:200]}...")
                
                if 'choices' in result and result['choices']:
                    description = result['choices'][0]['message']['content'].strip()
                    print(f"✅ Successfully received description for {class_name}")
                    return description
                else:
                    error_msg = f"No choices in response: {result}"
                    print(f"❌ {error_msg}")
                    return f"Error: {error_msg}"
            else:
                error_msg = f"API Error {response.status_code}: {response.text}"
                print(f"❌ {error_msg}")
                return f"Error: {error_msg}"
                
        except Exception as e:
            error_msg = f"Error: {str(e)}"
            print(error_msg)
            return f"Error loading description. Please check your connection."

    def _draw_info_panel(self, frame: np.ndarray):
        """Draw information panel for locked target with AI-generated content"""
        try:
            h, w = frame.shape[:2]
            
            # Panel dimensions
            panel_x = 20
            panel_y = h - 250
            panel_w = w - 40
            panel_h = 230
            
            # Panel background
            cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), 
                         (0, 0, 0), -1)
            cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), 
                         (0, 255, 255), 3)
            
            # Get target info
            class_name = self.locked_target['class_name']
            info = self.generate_info(class_name)
            
            y_offset = panel_y + 30
            
            # Title with language indicator
            title = f"{class_name.title()} ({self.language})"
            cv2.putText(frame, title, (panel_x + 20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            y_offset += 40
            
            # Check for AI description in cache
            cache_key = f"{class_name}_{self.language}"
            
            if cache_key in self.ai_descriptions:
                # Show AI-generated description
                description = self.ai_descriptions[cache_key]
                if description.startswith("Error:"):
                    color = (255, 100, 100)  # Light red for errors
                    source = "Error loading AI description"
                else:
                    color = (200, 255, 200)  # Light green for AI content
                    source = "AI Description:"
            else:
                # Show static description while loading
                description = info.get('summary', 'No information available')
                color = (255, 255, 255)  # White for static content
                source = "Loading AI description..."
                
                # Start background task to fetch AI description if not already in progress
                if not self._ai_fetch_in_progress:
                    print(f"� Starting background fetch for {class_name}")
                    self._ai_fetch_in_progress = True
                    threading.Thread(
                        target=self._fetch_ai_description,
                        args=(class_name,),
                        daemon=True
                    ).start()
                    self._ai_fetch_in_progress = True
                    threading.Thread(target=self._fetch_ai_description, args=(class_name,), daemon=True).start()
            
            # Draw source indicator
            cv2.putText(frame, source, (panel_x + 20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100) if 'AI' in source else (100, 200, 255), 1)
            y_offset += 25
            
            # Improved text wrapping with proper line breaks
            import textwrap
            
            # Calculate max width based on panel width (in characters, approximate)
            max_width = 60  # Adjust this value based on your font size and panel width
            
            # Split the description into lines with proper wrapping
            wrapped_lines = []
            for paragraph in description.split('\n'):
                wrapped_lines.extend(textwrap.wrap(paragraph, width=max_width))
            
            # Limit to 5 lines max to fit in the panel
            wrapped_lines = wrapped_lines[:5]
            
            # Display each line
            for line in wrapped_lines:
                cv2.putText(frame, line, (panel_x + 20, y_offset), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                y_offset += 20
                
                # Stop if we're running out of space
                if y_offset > panel_y + panel_h - 30:
                    if line != wrapped_lines[-1]:  # If not the last line
                        cv2.putText(frame, "...", (panel_x + 20, y_offset), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    break
                
                # Stop if we're running out of space
                if y_offset > panel_y + panel_h - 30:
                    break
            
            # Add a note about cycling info
            cv2.putText(frame, "Press 'T' to listen the information through audio", 
                       (panel_x + 20, panel_y + panel_h - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 255), 1)
            
        except Exception as e:
            print(f"❌ Info panel error: {e}")
            
    def _fetch_ai_description(self, class_name: str):
        """Fetch AI description in a background thread with better error handling"""
        try:
            print(f"🔍 Starting AI description fetch for: {class_name} in {self.language}")
            
            # Create a new event loop for this thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                # Get the description with a timeout
                cache_key = f"{class_name}_{self.language}"
                
                # Print debug info
                print(f"🔑 Cache key: {cache_key}")
                print(f"🌐 Language: {self.language}")
                print(f"🔍 Looking up in cache...")
                
                # Check if already in cache
                if cache_key in self.ai_descriptions:
                    print(f"✅ Found in cache: {self.ai_descriptions[cache_key][:50]}...")
                    return
                
                print(f"🌐 Fetching from API...")
                description = loop.run_until_complete(
                    asyncio.wait_for(
                        self._get_ai_description(class_name),
                        timeout=15  # Increased timeout to 15 seconds
                    )
                )
                
                print(f"📥 API Response: {description[:100]}..." if description else "❌ No description returned")
                
                # Store the result in the cache
                if description and not description.startswith("Error:"):
                    self.ai_descriptions[cache_key] = description
                    print(f"✅ Cached AI description for {class_name}")
                else:
                    print(f"❌ Failed to get valid description for {class_name}")
                    
            except asyncio.TimeoutError:
                print(f"⏱️ Timeout while fetching description for {class_name}")
            except Exception as e:
                print(f"❌ Error in AI fetch: {str(e)}")
                import traceback
                traceback.print_exc()
            finally:
                # Close the loop when done
                loop.close()
                
        except Exception as e:
            print(f"❌ Fatal error in background fetch: {str(e)}")
            import traceback
            traceback.print_exc()
        finally:
            self._ai_fetch_in_progress = False
            print("ℹ️ Background fetch completed")
    
    def _draw_controls(self, frame: np.ndarray):
        """Draw control instructions and microphone button"""
        try:
            h, w = frame.shape[:2]
            
            controls = [
                "CONTROLS:",
                "L - Lock & Cycle Target", 
                "T - Listen in Audio",
                "M - Ask about Object",
                "X - Clear Target",
                "Q - Quit"
            ]
            
            y_start = 20
            for i, control in enumerate(controls):
                color = (0, 255, 255) if i == 0 else (255, 255, 255)
                thickness = 2 if i == 0 else 1
                cv2.putText(frame, control, (w - 200, y_start + i * 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)
            
            # Show listening indicator if active
            if self.mic_active:
                cv2.putText(frame, "LISTENING...", (w - 150, h - 20), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
        except Exception as e:
            print(f"❌ Controls error: {e}")
    
    def update_fps(self):
        """Update FPS counter"""
        self.frame_count += 1
        current_time = time.time()
        if self.frame_count > 0:
            self.fps = self.frame_count / (current_time - self.start_time)
    
    def start_voice_query(self):
        """Start voice query for the locked object"""
        if not self.locked_target:
            print("⚠️ Please lock a target first")
            return
            
        def listen_and_process():
            try:
                self.mic_active = True
                print("🎤 Listening... (speak now)")
                
                # Reset TTS before listening
                if not self.reset_tts_engine():
                    print("⚠️ Could not initialize TTS engine")
                    return
                    
                with sr.Microphone() as source:
                    self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                    audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=5)
                    
                    print("🔍 Processing your question...")
                    question = self.recognizer.recognize_google(audio)
                    print(f"🎤 You asked: {question}")
                    
                    # Get object info
                    class_name = self.locked_target['class_name']
                    info = self.generate_info(class_name)
                    
                    # Create a prompt for the AI
                    prompt = f"Answer this question about a {class_name} in 1-2 sentences: {question}"
                    
                    # Get AI response
                    response = self._get_ai_response(prompt)
                    print(f"🤖 {response}")
                    
                    # Speak the response with fresh TTS
                    if not self.reset_tts_engine():
                        print("⚠️ Could not initialize TTS for response")
                        return
                    self.speak_text(response)
                    
            except sr.WaitTimeoutError:
                print("⏱️ Listening timed out")
                self.speak_text("I didn't hear anything. Please try again.")
            except sr.UnknownValueError:
                print("❌ Could not understand audio")
                self.speak_text("Sorry, I couldn't understand that. Please try again.")
            except Exception as e:
                print(f"❌ Error in speech recognition: {e}")
                self.speak_text("Sorry, I encountered an error. Please try again.")
            finally:
                self.mic_active = False
        
        # Start listening in a separate thread
        threading.Thread(target=listen_and_process, daemon=True).start()
    
    def reset_tts_engine(self):
        """Reset the TTS engine to ensure clean state"""
        try:
            if self.tts_engine:
                self.tts_engine.stop()
                self.tts_engine = None
            
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 150)
            self.tts_engine.setProperty('volume', 1.0)
            return True
        except Exception as e:
            print(f"⚠️ Error resetting TTS engine: {e}")
            return False
            
    def speak_text(self, text: str):
        """Speak the given text"""
        if not self.reset_tts_engine():
            print("⚠️ Text-to-speech engine not available")
            return
            
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"❌ Error in text-to-speech: {e}")
            # Try to reinitialize for next time
            self.reset_tts_engine()
    
    def _get_ai_response(self, prompt: str) -> str:
        """Get a response from the AI for the given prompt"""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/yourusername/ai-vision-assistant",
                "X-Title": "AI Vision Assistant"
            }
            
            data = {
                "model": "openai/gpt-3.5-turbo",  # Using a more reliable model
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant that provides concise answers in 1-2 sentences."},
                    {"role": "user", "content": prompt}
                ]
            }
            
            response = requests.post(
                self.api_url,
                headers=headers,
                json=data,  # Using json parameter for automatic serialization
                timeout=15
            )
            
            if response.status_code == 200:
                result = response.json()
                if 'choices' in result and result['choices']:
                    return result['choices'][0]['message']['content'].strip()
            
            return "I'm sorry, I couldn't generate a response at the moment."
            
        except Exception as e:
            print(f"❌ Error getting AI response: {e}")
            return "I'm sorry, I encountered an error while processing your request."
    
    def run(self):
        """Main run loop"""
        print("🎬 Starting Full Screen Object Recognition...")
        print("📋 Controls:")
        print("   L - Lock Target")
        print("   C - Cycle Target")
        print("   T - Listen in Audio")
        print("   X - Clear Target")
        print("   Q - Quit")
        print("   Click the mic icon to ask about the locked object")
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            return
            
        
        # Set camera for full screen
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("✅ Camera initialized")
        
        # Create full screen window
        cv2.namedWindow("AI Object Recognition", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("AI Object Recognition", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Error reading frame")
                    break
                
                # Detect objects
                detections = self.detect_objects(frame)
                
                # Draw UI
                frame = self.draw_ui(frame, detections)
                
                # Show frame
                cv2.imshow("AI Object Recognition", frame)
                
                # Update FPS
                self.update_fps()
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # Q or ESC
                    break
                elif key == ord('l'):  # Lock target
                    if detections:
                        self.lock_target(detections)
                elif key == ord('c'):  # Cycle target
                    if detections:
                        self.cycle_target(detections)
                elif key == ord('i'):  # Cycle info
                    if self.locked_target:
                        self.cycle_info()
                elif key == ord('x'):  # Clear target
                    self.clear_target()
                elif key == ord('t') and self.locked_target:  # Speak description
                    # Reset TTS before speaking description
                    if not self.reset_tts_engine():
                        print("⚠️ Could not initialize TTS engine")
                    else:
                        threading.Thread(
                            target=self.speak_description,
                            args=(self.locked_target['class_name'],),
                            daemon=True
                        ).start()
                elif key == ord('m') and self.locked_target and not self.mic_active:  # Start voice query
                    # Reset TTS before starting voice query
                    if not self.reset_tts_engine():
                        print("⚠️ Could not initialize TTS engine")
                    else:
                        self.start_voice_query()
        
        except KeyboardInterrupt:
            print("\n⏹️ Interrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            print("✅ System stopped")

def main():
    """Main function"""
    import argparse
    
    # Set up command line arguments
    parser = argparse.ArgumentParser(description='AI Object Recognition System')
    parser.add_argument('--language', type=str, default='English',
                      choices=['English', 'Hindi', 'Marathi', 'Tamil', 'Punjabi'],
                      help='Language for object descriptions')
    args = parser.parse_args()
    
    try:
        detector = FullScreenDetector(language=args.language)
        print(f"🌐 Language set to: {args.language}")
        detector.run()
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    return 0

if __name__ == "__main__":
    exit(main())
