#!/usr/bin/env python3
"""
Create Detection Analytics Database
Creates a SQLite database for storing detection analytics data
"""

import sqlite3
import json
from datetime import datetime

def create_analytics_database():
    """Create the detection analytics database with proper schema"""
    
    # Connect to database (creates if doesn't exist)
    conn = sqlite3.connect('detection_analytics.db')
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS detection_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT UNIQUE NOT NULL,
            start_time DATETIME NOT NULL,
            end_time DATETIME,
            total_detections INTEGER DEFAULT 0,
            total_frames INTEGER DEFAULT 0,
            avg_fps REAL DEFAULT 0.0,
            device_type TEXT,
            model_used TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            frame_number INTEGER NOT NULL,
            timestamp DATETIME NOT NULL,
            class_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox_x1 INTEGER NOT NULL,
            bbox_y1 INTEGER NOT NULL,
            bbox_x2 INTEGER NOT NULL,
            bbox_y2 INTEGER NOT NULL,
            center_x INTEGER NOT NULL,
            center_y INTEGER NOT NULL,
            is_locked BOOLEAN DEFAULT FALSE,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES detection_sessions (session_id)
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS target_locks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            detection_id INTEGER NOT NULL,
            lock_time DATETIME NOT NULL,
            unlock_time DATETIME,
            info_cycles INTEGER DEFAULT 0,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES detection_sessions (session_id),
            FOREIGN KEY (detection_id) REFERENCES detections (id)
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS performance_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            timestamp DATETIME NOT NULL,
            fps REAL NOT NULL,
            inference_time_ms REAL NOT NULL,
            preprocess_time_ms REAL NOT NULL,
            postprocess_time_ms REAL NOT NULL,
            memory_usage_mb REAL,
            cpu_usage_percent REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES detection_sessions (session_id)
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS object_statistics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            class_name TEXT NOT NULL,
            total_detections INTEGER DEFAULT 0,
            avg_confidence REAL DEFAULT 0.0,
            first_detected DATETIME,
            last_detected DATETIME,
            total_lock_time_seconds REAL DEFAULT 0.0,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create indexes for better performance
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_detections_session ON detections(session_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(class_name)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections(timestamp)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_locks_session ON target_locks(session_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_metrics_session ON performance_metrics(session_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_objects_class ON object_statistics(class_name)')
    
    # Insert some sample data
    sample_session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    cursor.execute('''
        INSERT OR IGNORE INTO detection_sessions 
        (session_id, start_time, device_type, model_used) 
        VALUES (?, ?, ?, ?)
    ''', (sample_session_id, datetime.now().isoformat(), 'CPU', 'yolov8n.pt'))
    
    # Insert some sample object statistics
    sample_objects = [
        ('person', 0, 0.0, None, None, 0.0),
        ('bottle', 0, 0.0, None, None, 0.0),
        ('chair', 0, 0.0, None, None, 0.0),
        ('book', 0, 0.0, None, None, 0.0),
        ('cell phone', 0, 0.0, None, None, 0.0),
        ('laptop', 0, 0.0, None, None, 0.0),
        ('tv', 0, 0.0, None, None, 0.0),
        ('bed', 0, 0.0, None, None, 0.0),
        ('dog', 0, 0.0, None, None, 0.0),
        ('car', 0, 0.0, None, None, 0.0)
    ]
    
    cursor.executemany('''
        INSERT OR IGNORE INTO object_statistics 
        (class_name, total_detections, avg_confidence, first_detected, last_detected, total_lock_time_seconds) 
        VALUES (?, ?, ?, ?, ?, ?)
    ''', sample_objects)
    
    # Commit and close
    conn.commit()
    conn.close()
    
    print("✅ Detection Analytics Database created successfully!")
    print(f"📊 Database: detection_analytics.db")
    print(f"📋 Tables created:")
    print(f"   - detection_sessions")
    print(f"   - detections") 
    print(f"   - target_locks")
    print(f"   - performance_metrics")
    print(f"   - object_statistics")
    print(f"📈 Sample data inserted for common objects")

if __name__ == "__main__":
    create_analytics_database()
