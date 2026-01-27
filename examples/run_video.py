#!/usr/bin/env python3
"""
Run RoadWatch on video file
"""

import sys
import os
import argparse

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.roadwatch import RoadWatch


def main():
    """Run RoadWatch on video file"""
    parser = argparse.ArgumentParser(description='RoadWatch Video File Processor')
    parser.add_argument('video_path', type=str, help='Path to video file')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable real-time display')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found: {args.video_path}")
        sys.exit(1)
    
    print("=" * 60)
    print("RoadWatch - Video File Processor")
    print("=" * 60)
    print(f"Video: {args.video_path}")
    print(f"Config: {args.config}")
    print()
    
    try:
        # Create RoadWatch system
        roadwatch = RoadWatch(config_path=args.config)
        
        # Set video source
        roadwatch.video_processor.source = args.video_path
        
        # Disable display if requested
        if args.no_display:
            roadwatch.config['video']['display_realtime'] = False
        
        # Run system
        roadwatch.run()
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
