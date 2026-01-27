#!/usr/bin/env python3
"""
Quick start script for RoadWatch detection system
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.roadwatch import RoadWatch


def main():
    """Run RoadWatch with default settings"""
    print("=" * 60)
    print("RoadWatch - Traffic Violation Detection System")
    print("=" * 60)
    print()
    print("Starting detection system with default configuration...")
    print("Press 'q' to quit")
    print()
    
    try:
        # Create and run RoadWatch system
        roadwatch = RoadWatch(config_path='config.yaml')
        roadwatch.run()
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure config.yaml exists in the root directory")
        sys.exit(1)
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
