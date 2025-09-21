#!/usr/bin/env python3
"""
Demo Script - Simple demonstration of ingredient scaling
Run this first to test if everything is working
"""

import sys
import os

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from ingredient_scaling_system import (
    IngredientScaler, 
    LinearScalingMethod, 
    RatioScalingMethod,
    PowerScalingMethod,
    WeightedAverageScalingMethod
)

def simple_demo():
    """Simple demonstration of scaling functionality"""
    
    print("=== INGREDIENT SCALING DEMO ===")
    print()
    
    # Sample data for demo
    sample_data = {
        "paneer_butter_masala": {
            "serving_2": {
                "paneer": "400g",
                "onion": "2 medium", 
                "tomato": "4 medium",
                "butter": "4 tbsp",
                "cream": "100ml"
            },
            "serving_4": {
                "paneer": "800g",
                "onion": "4 medium",
                "tomato": "8 medium", 
                "butter": "8 tbsp",
                "cream": "200ml"
            }
        }
    }
    
    # Initialize scaler
    scaler = IngredientScaler(json_data=sample_data)
    
    # Create methods
    methods = [
        LinearScalingMethod(),
        RatioScalingMethod(),
        PowerScalingMethod(),
        WeightedAverageScalingMethod()
    ]
    
    recipe_name = "paneer_butter_masala"
    
    print(f"Recipe: {recipe_name}")
    print("=" * (len(recipe_name) + 8))
    
    # Show original data
    print("\nOriginal data:")
    print("Serving 2:")
    for ingredient in scaler.get_ingredients_for_recipe(recipe_name):
        original = sample_data[recipe_name]["serving_2"][ingredient]
        parsed = scaler.get_quantity(recipe_name, 2, ingredient)
        print(f"  {ingredient}: {original} (parsed: {parsed})")
    
    print("\nServing 4:")
    for ingredient in scaler.get_ingredients_for_recipe(recipe_name):
        original = sample_data[recipe_name]["serving_4"][ingredient]
        parsed = scaler.get_quantity(recipe_name, 4, ingredient)
        print(f"  {ingredient}: {original} (parsed: {parsed})")
    
    # Scale to different serving sizes
    target_servings = [1, 3, 6]
    
    for target_serving in target_servings:
        print(f"\n{'='*50}")
        print(f"SCALING TO SERVING {target_serving}")
        print(f"{'='*50}")
        
        for method in methods:
            print(f"\n{method.get_name()}:")
            print("-" * (len(method.get_name()) + 1))
            
            scaled_recipe = scaler.scale_recipe(recipe_name, 2, 4, target_serving, method)
            
            for ingredient, quantity in scaled_recipe.items():
                print(f"  {ingredient}: {quantity:.2f}")
    
    print(f"\n{'='*50}")
    print("DEMO COMPLETE!")
    print(f"{'='*50}")

if __name__ == "__main__":
    simple_demo()