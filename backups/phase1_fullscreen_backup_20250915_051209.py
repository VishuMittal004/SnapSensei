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
from typing import Dict, List, Any, Optional
from ultralytics import YOLO
import torch

class FullScreenDetector:
    """Simple full-screen object detector with core features"""
    
    def __init__(self):
        """Initialize the detector"""
        print("🚀 Starting Full Screen AI Object Recognition...")
        
        # Detection settings
        self.confidence_threshold = 0.5
        self.nms_threshold = 0.4
        self.max_detections = 50
        
        
        # Target system
        self.locked_target = None
        self.target_index = 0
        self.info_cycle_index = 0
        self.info_cycle_timer = 0
        self.info_cycle_interval = 2.0  # seconds
        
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
                    self.model = YOLO(model_path)
                    break
            
            if self.model is None:
                print("📥 Downloading YOLOv8n...")
                self.model = YOLO('yolov8n.pt')
            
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
        """Load knowledge base"""
        try:
            if os.path.exists('phase1_knowledge_base.json'):
                with open('phase1_knowledge_base.json', 'r', encoding='utf-8') as f:
                    self.knowledge_base = json.load(f)
                print(f"📚 Loaded {len(self.knowledge_base)} objects")
            else:
                print("⚠️ No knowledge base found")
                self.knowledge_base = {}
        except Exception as e:
            print(f"❌ Knowledge base error: {e}")
            self.knowledge_base = {}
    
    def detect_objects(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect all objects in frame"""
        try:
            results = self.model(frame, conf=self.confidence_threshold, iou=self.nms_threshold, max_det=self.max_detections)
            
            detections = []
            if results and len(results) > 0:
                result = results[0]
                
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for i, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                        class_name = self.model.names[class_id]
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
            # Cycle through targets
            if self.target_index >= len(detections):
                self.target_index = 0
            
            self.locked_target = detections[self.target_index].copy()
            self.info_cycle_index = 0
            self.info_cycle_timer = time.time()
            
            print(f"🎯 Locked: {self.locked_target['class_name']} (ID: {self.locked_target['id']})")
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
            print(f"🔄 Cycled info for {self.locked_target['class_name']}: {self.info_cycle_index + 1}/3")
    
    def generate_info(self, class_name: str) -> Dict[str, Any]:
        """Generate information for locked target"""
        try:
            # Manual info cycling only - no automatic cycling
            # Info will only cycle when user presses 'I' key
            
            # Look up in knowledge base
            if class_name.lower() in self.knowledge_base:
                kb_data = self.knowledge_base[class_name.lower()]
                
                info = {
                    'title': f"About {class_name.title()}",
                    'summary': kb_data.get('fun_fact_pro', f"Information about {class_name}"),
                    'facts': [
                        f"Material: {kb_data.get('material', 'Unknown')}",
                        f"Usage: {kb_data.get('usage', 'Various purposes')}",
                        f"Safety: {kb_data.get('hazard', 'Handle with care')}"
                    ],
                    'cycle_index': self.info_cycle_index
                }
                
                # Add distinguishing features if available
                if 'distinguishing_features' in kb_data:
                    info['facts'].append(f"Key features: {kb_data['distinguishing_features']}")
            else:
                # Fallback info
                info = {
                    'title': f"Object: {class_name.title()}",
                    'summary': f"This is a {class_name} with various characteristics.",
                    'facts': [
                        f"Type: {class_name}",
                        f"Confidence: {self.locked_target.get('confidence', 0.0):.2f}",
                        f"Position: {self.locked_target.get('center', (0, 0))}"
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
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                # Draw clean label without dimensions
                label = f"{class_name}: {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                
                # Label background
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), color, -1)
                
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
    
    def _draw_info_panel(self, frame: np.ndarray):
        """Draw information panel for locked target"""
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
            info = self.generate_info(self.locked_target['class_name'])
            
            y_offset = panel_y + 30
            
            # Title
            title = info.get('title', 'No Target')
            cv2.putText(frame, title, (panel_x + 20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            y_offset += 40
            
            # Summary
            summary = info.get('summary', 'No information available')
            # Wrap text
            words = summary.split()
            lines = []
            current_line = ""
            for word in words:
                if len(current_line + " " + word) < 80:
                    current_line += " " + word if current_line else word
                else:
                    lines.append(current_line)
                    current_line = word
            if current_line:
                lines.append(current_line)
            
            for line in lines[:3]:  # Max 3 lines
                cv2.putText(frame, line, (panel_x + 20, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_offset += 25
            
            # Facts
            facts = info.get('facts', [])
            if facts and len(facts) > self.info_cycle_index:
                fact = facts[self.info_cycle_index]
                fact_text = f"Fact: {fact}"
                cv2.putText(frame, fact_text, (panel_x + 20, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                y_offset += 25
                
                # Cycle indicator
                cycle_text = f"({self.info_cycle_index + 1}/{len(facts)})"
                cv2.putText(frame, cycle_text, (panel_x + 20, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
        except Exception as e:
            print(f"❌ Info panel error: {e}")
    
    def _draw_controls(self, frame: np.ndarray):
        """Draw control instructions"""
        try:
            h, w = frame.shape[:2]
            
            controls = [
                "CONTROLS:",
                "L - Lock Target",
                "C - Cycle Target", 
                "I - Cycle Info",
                "X - Clear Target",
                "Q - Quit"
            ]
            
            y_start = 20
            for i, control in enumerate(controls):
                color = (0, 255, 255) if i == 0 else (255, 255, 255)
                thickness = 2 if i == 0 else 1
                cv2.putText(frame, control, (w - 200, y_start + i * 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)
            
        except Exception as e:
            print(f"❌ Controls error: {e}")
    
    def update_fps(self):
        """Update FPS counter"""
        self.frame_count += 1
        current_time = time.time()
        if self.frame_count > 0:
            self.fps = self.frame_count / (current_time - self.start_time)
    
    def run(self):
        """Main run loop"""
        print("🎬 Starting Full Screen Object Recognition...")
        print("📋 Controls:")
        print("   L - Lock Target")
        print("   C - Cycle Target")
        print("   I - Cycle Info")
        print("   X - Clear Target")
        print("   Q - Quit")
        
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
        
        except KeyboardInterrupt:
            print("\n⏹️ Interrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            print("✅ System stopped")

def main():
    """Main function"""
    try:
        detector = FullScreenDetector()
        detector.run()
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
