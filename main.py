#!/usr/bin/env python3
"""
Main Runner Script for Food-AI Ingredient Scaling Project
This is the main entry point for running the complete evaluation
"""

import os
import sys
import argparse

def main():
    """Main function with command line options"""
    
    parser = argparse.ArgumentParser(description='Food-AI Ingredient Scaling Project')
    parser.add_argument('--demo', action='store_true', 
                       help='Run simple demo instead of full evaluation')
    parser.add_argument('--trials', type=int, default=20,
                       help='Number of evaluation trials (default: 20)')
    parser.add_argument('--json-file', type=str, default='data/paneer_recipes.json',
                       help='Path to JSON recipe file')
    
    args = parser.parse_args()
    
    if args.demo:
        print("Running demo...")
        from src.demo_script import simple_demo
        simple_demo()
    else:
        print("Running full evaluation...")
        # Import and run full evaluation
        sys.path.append('src')
        from evaluation_runner import main as run_evaluation
        run_evaluation()

if __name__ == "__main__":
    main()