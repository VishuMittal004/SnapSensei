import os
import xml.etree.ElementTree as ET
import json
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
import sys

# Base directory containing all dataset archives
BASE_DIR = Path(__file__).parent / "dataset"

# Output directory for analysis results
OUTPUT_DIR = Path(__file__).parent / "analysis_results"
OUTPUT_DIR.mkdir(exist_ok=True)

def analyze_archive(archive_path):
    """Analyze a single archive directory."""
    print(f"\nAnalyzing {os.path.basename(archive_path)}...")
    
    # Initialize stats
    stats = {
        'total_files': 0,
        'image_files': 0,
        'annotation_files': 0,
        'image_exts': set(),
        'annotation_exts': set(),
        'classes': set(),
        'image_sizes': [],
        'annotations': 0,
        'errors': []
    }
    
    try:
        # Walk through the archive
        for root, dirs, files in os.walk(archive_path):
            for file in files:
                file_path = os.path.join(root, file)
                ext = os.path.splitext(file)[1].lower()
                
                # Count file types
                if ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                    stats['image_exts'].add(ext)
                    stats['total_files'] += 1
                    stats['image_files'] += 1
                    
                    # Get image dimensions
                    try:
                        img = cv2.imread(file_path)
                        if img is not None:
                            h, w = img.shape[:2]
                            stats['image_sizes'].append((w, h))
                        else:
                            stats['errors'].append(f"Failed to read image: {file_path}")
                    except Exception as e:
                        stats['errors'].append(f"Error reading {file_path}: {str(e)}")
                        
                # Check for annotation files
                elif ext in ['.xml', '.json', '.txt']:
                    stats['annotation_exts'].add(ext)
                    stats['total_files'] += 1
                    stats['annotation_files'] += 1
                    
                    # Parse XML annotations (Pascal VOC format)
                    if ext == '.xml':
                        try:
                            tree = ET.parse(file_path)
                            root = tree.getroot()
                            
                            # For Pascal VOC format
                            for obj in root.findall('object'):
                                class_elem = obj.find('name')
                                if class_elem is not None and class_elem.text:
                                    class_name = class_elem.text.strip()
                                    if class_name:  # Only add non-empty class names
                                        stats['classes'].add(class_name)
                                        stats['annotations'] += 1
                        except Exception as e:
                            stats['errors'].append(f"Error parsing {file_path}: {str(e)}")
    except Exception as e:
        stats['errors'].append(f"Error walking through {archive_path}: {str(e)}")
    
    # Calculate average image size if we have any images
    if stats['image_sizes']:
        try:
            avg_w = int(np.mean([w for w, _ in stats['image_sizes']]))
            avg_h = int(np.mean([h for _, h in stats['image_sizes']]))
            stats['avg_image_size'] = f"{avg_w}x{avg_h}"
        except Exception as e:
            stats['errors'].append(f"Error calculating average image size: {str(e)}")
    
    return stats
    
    # Calculate average image size
    if stats['image_sizes']:
        avg_w = int(np.mean([w for w, _ in stats['image_sizes']]))
        avg_h = int(np.mean([h for _, h in stats['image_sizes']]))
        stats['avg_image_size'] = f"{avg_w}x{avg_h}"
    
    return stats

def main():
    """Main function to analyze all archives."""
    results = {}
    
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Find all archive directories
    try:
        archive_dirs = [os.path.join(BASE_DIR, d) for d in os.listdir(BASE_DIR) 
                       if os.path.isdir(os.path.join(BASE_DIR, d)) and 'archive' in d.lower()]
    except Exception as e:
        print(f"Error finding archive directories: {str(e)}")
        return
    
    if not archive_dirs:
        print("No archive directories found!")
        return
    
    print(f"Found {len(archive_dirs)} archive directories")
    
    # Analyze each archive
    for archive_dir in sorted(archive_dirs):
        try:
            archive_name = os.path.basename(archive_dir)
            results[archive_name] = analyze_archive(archive_dir)
        except Exception as e:
            print(f"Error analyzing {archive_dir}: {str(e)}")
    
    # Save detailed results
    output_file = os.path.join(OUTPUT_DIR, 'dataset_analysis.json')
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            # Convert sets to lists for JSON serialization
            serializable_results = {}
            for archive, stats in results.items():
                serializable_stats = stats.copy()
                serializable_stats['image_exts'] = list(stats['image_exts'])
                serializable_stats['annotation_exts'] = list(stats['annotation_exts'])
                serializable_stats['classes'] = list(stats['classes'])
                serializable_results[archive] = serializable_stats
            
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        print(f"\nAnalysis complete! Results saved to {output_file}")
    except Exception as e:
        print(f"Error saving results: {str(e)}")
    
    # Print summary
    print("\n=== Dataset Summary ===")
    total_images = 0
    total_annotations = 0
    all_classes = set()
    
    for archive, stats in results.items():
        print(f"\n{archive}:")
        print(f"  Total files: {stats.get('total_files', 0)}")
        print(f"  Image files: {stats.get('image_files', 0)}")
        print(f"  Annotation files: {stats.get('annotation_files', 0)}")
        print(f"  Image formats: {', '.join(stats.get('image_exts', [])) or 'None'}")
        print(f"  Annotation formats: {', '.join(stats.get('annotation_exts', [])) or 'None'}")
        
        classes = stats.get('classes', set())
        print(f"  Classes found: {len(classes)}")
        if classes:
            print(f"    {', '.join(sorted(classes))}")
            all_classes.update(classes)
        
        if 'avg_image_size' in stats:
            print(f"  Average image size: {stats['avg_image_size']}")
        
        annotations = stats.get('annotations', 0)
        print(f"  Total annotations: {annotations}")
        total_annotations += annotations
        total_images += stats.get('image_files', 0)
        
        # Print errors if any
        if 'errors' in stats and stats['errors']:
            print(f"  Errors encountered: {len(stats['errors'])}")
            for error in stats['errors'][:3]:  # Show first 3 errors
                print(f"    - {error}")
            if len(stats['errors']) > 3:
                print(f"    ... and {len(stats['errors']) - 3} more errors")
    
    # Print overall summary
    print("\n=== Overall Summary ===")
    print(f"Total archives analyzed: {len(results)}")
    print(f"Total images found: {total_images}")
    print(f"Total annotations: {total_annotations}")
    print(f"Unique classes across all datasets: {len(all_classes)}")
    if all_classes:
        print(f"All classes: {', '.join(sorted(all_classes))}")
    
    # Save class mapping
    if all_classes:
        class_mapping = {i: cls for i, cls in enumerate(sorted(all_classes))}
        class_mapping_file = os.path.join(OUTPUT_DIR, 'class_mapping.json')
        try:
            with open(class_mapping_file, 'w', encoding='utf-8') as f:
                json.dump(class_mapping, f, indent=2, ensure_ascii=False)
            print(f"\nClass mapping saved to {class_mapping_file}")
        except Exception as e:
            print(f"Error saving class mapping: {str(e)}")
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAnalysis interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)