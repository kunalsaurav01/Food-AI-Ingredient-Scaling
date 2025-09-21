#!/usr/bin/env python3
"""
Evaluation Runner for Ingredient Scaling Methods
This script runs the evaluation using the paneer_recipes.json file
"""

import json
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, Any

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from ingredient_scaling_system import IngredientScaler, Evaluator

def load_json_data(file_path: str) -> dict:
    """Load JSON data from file"""
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return None
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format in '{file_path}': {e}")
        return None

def create_results_dataframe(results: dict) -> pd.DataFrame:
    """Convert results to pandas DataFrame for easier analysis"""
    
    data = []
    for method_name, method_results in results.items():
        summary = method_results['summary']
        row = {
            'Method': method_name,
            'MAE_mean': summary['MAE_mean'],
            'MAE_std': summary['MAE_std'],
            'MAPE_mean': summary['MAPE_mean'],
            'MAPE_std': summary['MAPE_std'],
            'RMSE_mean': summary['RMSE_mean'],
            'RMSE_std': summary['RMSE_std'],
            'R2_mean': summary['R2_mean'],
            'R2_std': summary['R2_std']
        }
        data.append(row)
    
    return pd.DataFrame(data)

def create_visualizations(results_df: pd.DataFrame, output_dir: str = "results"):
    """Create visualization plots for the results"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Ingredient Scaling Methods Comparison', fontsize=16, fontweight='bold')
    
    # MAE comparison
    axes[0, 0].bar(results_df['Method'], results_df['MAE_mean'], 
                   yerr=results_df['MAE_std'], capsize=5, alpha=0.7)
    axes[0, 0].set_title('Mean Absolute Error (MAE)')
    axes[0, 0].set_ylabel('MAE')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # MAPE comparison
    axes[0, 1].bar(results_df['Method'], results_df['MAPE_mean'], 
                   yerr=results_df['MAPE_std'], capsize=5, alpha=0.7, color='orange')
    axes[0, 1].set_title('Mean Absolute Percentage Error (MAPE)')
    axes[0, 1].set_ylabel('MAPE (%)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # RMSE comparison
    axes[1, 0].bar(results_df['Method'], results_df['RMSE_mean'], 
                   yerr=results_df['RMSE_std'], capsize=5, alpha=0.7, color='green')
    axes[1, 0].set_title('Root Mean Square Error (RMSE)')
    axes[1, 0].set_ylabel('RMSE')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # R² comparison
    axes[1, 1].bar(results_df['Method'], results_df['R2_mean'], 
                   yerr=results_df['R2_std'], capsize=5, alpha=0.7, color='red')
    axes[1, 1].set_title('R-squared (R²)')
    axes[1, 1].set_ylabel('R²')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'method_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create a heatmap of normalized metrics
    plt.figure(figsize=(10, 6))
    
    # Normalize metrics for heatmap (lower is better for MAE, MAPE, RMSE; higher is better for R²)
    normalized_data = results_df.set_index('Method')[['MAE_mean', 'MAPE_mean', 'RMSE_mean', 'R2_mean']].copy()
    
    # For MAE, MAPE, RMSE: normalize by inverting (1 - normalized_value)
    for col in ['MAE_mean', 'MAPE_mean', 'RMSE_mean']:
        max_val = normalized_data[col].max()
        min_val = normalized_data[col].min()
        normalized_data[col] = 1 - (normalized_data[col] - min_val) / (max_val - min_val)
    
    # For R²: keep as is (higher is better)
    max_val = normalized_data['R2_mean'].max()
    min_val = normalized_data['R2_mean'].min()
    normalized_data['R2_mean'] = (normalized_data['R2_mean'] - min_val) / (max_val - min_val)
    
    sns.heatmap(normalized_data.T, annot=True, cmap='RdYlGn', center=0.5,
                cbar_kws={'label': 'Performance Score (Higher is Better)'})
    plt.title('Normalized Performance Heatmap')
    plt.ylabel('Metrics')
    plt.xlabel('Methods')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.show()

def save_detailed_results(results: dict, output_dir: str = "results"):
    """Save detailed results to files"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save complete results as JSON
    with open(os.path.join(output_dir, 'complete_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create and save summary DataFrame
    results_df = create_results_dataframe(results)
    results_df.to_csv(os.path.join(output_dir, 'summary_results.csv'), index=False)
    
    # Save detailed analysis
    with open(os.path.join(output_dir, 'analysis_report.txt'), 'w') as f:
        f.write("INGREDIENT SCALING METHODS EVALUATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("SUMMARY OF RESULTS:\n")
        f.write("-" * 20 + "\n")
        for _, row in results_df.iterrows():
            f.write(f"\n{row['Method']}:\n")
            f.write(f"  MAE: {row['MAE_mean']:.4f} ± {row['MAE_std']:.4f}\n")
            f.write(f"  MAPE: {row['MAPE_mean']:.2f}% ± {row['MAPE_std']:.2f}%\n")
            f.write(f"  RMSE: {row['RMSE_mean']:.4f} ± {row['RMSE_std']:.4f}\n")
            f.write(f"  R²: {row['R2_mean']:.4f} ± {row['R2_std']:.4f}\n")
        
        # Find best method for each metric
        f.write(f"\nBEST METHODS BY METRIC:\n")
        f.write("-" * 25 + "\n")
        f.write(f"Best MAE: {results_df.loc[results_df['MAE_mean'].idxmin(), 'Method']} "
                f"({results_df['MAE_mean'].min():.4f})\n")
        f.write(f"Best MAPE: {results_df.loc[results_df['MAPE_mean'].idxmin(), 'Method']} "
                f"({results_df['MAPE_mean'].min():.2f}%)\n")
        f.write(f"Best RMSE: {results_df.loc[results_df['RMSE_mean'].idxmin(), 'Method']} "
                f"({results_df['RMSE_mean'].min():.4f})\n")
        f.write(f"Best R²: {results_df.loc[results_df['R2_mean'].idxmax(), 'Method']} "
                f"({results_df['R2_mean'].max():.4f})\n")
    
    return results_df

def demonstrate_scaling_example(scaler: IngredientScaler):
    """Demonstrate scaling with a practical example"""
    
    print("\n" + "="*60)
    print("PRACTICAL SCALING DEMONSTRATION")
    print("="*60)
    
    # Get first recipe
    recipe_name = scaler.get_recipe_names()[0]
    print(f"\nRecipe: {recipe_name}")
    print("-" * (len(recipe_name) + 8))
    
    # Show original quantities for serving 2 and 3
    print(f"\nOriginal quantities:")
    print(f"Serving 2:")
    for ingredient in scaler.get_ingredients_for_recipe(recipe_name):
        qty = scaler.get_quantity(recipe_name, 2, ingredient)
        original_str = scaler.data[recipe_name]["serving_2"][ingredient]
        print(f"  {ingredient}: {original_str} (parsed: {qty:.2f})")
    
    print(f"\nServing 3:")
    for ingredient in scaler.get_ingredients_for_recipe(recipe_name):
        qty = scaler.get_quantity(recipe_name, 3, ingredient)
        original_str = scaler.data[recipe_name]["serving_3"][ingredient]
        print(f"  {ingredient}: {original_str} (parsed: {qty:.2f})")
    
    # Scale to serving 5 using different methods
    print(f"\nScaled quantities for Serving 5 (using servings 2 and 3 as reference):")
    
    for method in scaler.methods[:3]:  # Show first 3 methods
        print(f"\n{method.get_name()}:")
        scaled_recipe = scaler.scale_recipe(recipe_name, 2, 3, 5, method)
        for ingredient, qty in scaled_recipe.items():
            print(f"  {ingredient}: {qty:.2f}")

def main():
    """Main execution function"""
    
    print("Food-AI Ingredient Scaling Evaluation")
    print("=" * 40)
    
    # Load data
    json_file_path = os.path.join("data", "paneer_recipes.json")
    
    # Try to load actual data, fall back to sample data if not available
    data = load_json_data(json_file_path)
    
    if data is None:
        print("Using sample data for demonstration...")
        # Use sample data
        data = {
            "paneer_butter_masala": {
                "serving_1": {
                    "paneer": "200g", "onion": "1 medium", "tomato": "2 medium",
                    "butter": "2 tbsp", "cream": "50ml", "ginger_garlic_paste": "1 tsp",
                    "red_chili_powder": "1/2 tsp", "garam_masala": "1/4 tsp", "salt": "1/2 tsp"
                },
                "serving_2": {
                    "paneer": "400g", "onion": "2 medium", "tomato": "4 medium",
                    "butter": "4 tbsp", "cream": "100ml", "ginger_garlic_paste": "2 tsp",
                    "red_chili_powder": "1 tsp", "garam_masala": "1/2 tsp", "salt": "1 tsp"
                },
                "serving_3": {
                    "paneer": "600g", "onion": "3 medium", "tomato": "6 medium",
                    "butter": "6 tbsp", "cream": "150ml", "ginger_garlic_paste": "3 tsp",
                    "red_chili_powder": "1.5 tsp", "garam_masala": "3/4 tsp", "salt": "1.5 tsp"
                },
                "serving_4": {
                    "paneer": "800g", "onion": "4 medium", "tomato": "8 medium",
                    "butter": "8 tbsp", "cream": "200ml", "ginger_garlic_paste": "4 tsp",
                    "red_chili_powder": "2 tsp", "garam_masala": "1 tsp", "salt": "2 tsp"
                }
            },
            "palak_paneer": {
                "serving_1": {
                    "paneer": "150g", "spinach": "300g", "onion": "1 small",
                    "tomato": "1 medium", "oil": "2 tbsp", "cream": "30ml",
                    "ginger_garlic_paste": "1 tsp", "cumin_seeds": "1/2 tsp", "salt": "1/2 tsp"
                },
                "serving_2": {
                    "paneer": "300g", "spinach": "600g", "onion": "2 small",
                    "tomato": "2 medium", "oil": "4 tbsp", "cream": "60ml",
                    "ginger_garlic_paste": "2 tsp", "cumin_seeds": "1 tsp", "salt": "1 tsp"
                },
                "serving_3": {
                    "paneer": "450g", "spinach": "900g", "onion": "3 small",
                    "tomato": "3 medium", "oil": "6 tbsp", "cream": "90ml",
                    "ginger_garlic_paste": "3 tsp", "cumin_seeds": "1.5 tsp", "salt": "1.5 tsp"
                },
                "serving_4": {
                    "paneer": "600g", "spinach": "1200g", "onion": "4 small",
                    "tomato": "4 medium", "oil": "8 tbsp", "cream": "120ml",
                    "ginger_garlic_paste": "4 tsp", "cumin_seeds": "2 tsp", "salt": "2 tsp"
                }
            }
        }
    
    # Initialize scaler and evaluator
    scaler = IngredientScaler(json_data=data)
    evaluator = Evaluator(scaler)
    
    print(f"\nLoaded {len(scaler.get_recipe_names())} recipes:")
    for recipe in scaler.get_recipe_names():
        ingredient_count = len(scaler.get_ingredients_for_recipe(recipe))
        print(f"  - {recipe}: {ingredient_count} ingredients")
    
    # Run evaluation
    print(f"\nRunning comprehensive evaluation...")
    results = evaluator.comprehensive_evaluation(num_trials=20)
    
    # Save results
    print("Saving results...")
    results_df = save_detailed_results(results)
    
    # Create visualizations
    print("Creating visualizations...")
    create_visualizations(results_df)
    
    # Print summary
    print("\n" + "="*80)
    print("EVALUATION COMPLETE - SUMMARY")
    print("="*80)
    
    # Find best overall method (lowest average rank across metrics)
    ranks = {}
    for _, row in results_df.iterrows():
        method = row['Method']
        # Calculate ranks (lower is better for MAE, MAPE, RMSE; higher is better for R²)
        mae_rank = results_df['MAE_mean'].rank().loc[results_df['Method'] == method].iloc[0]
        mape_rank = results_df['MAPE_mean'].rank().loc[results_df['Method'] == method].iloc[0]
        rmse_rank = results_df['RMSE_mean'].rank().loc[results_df['Method'] == method].iloc[0]
        r2_rank = results_df['R2_mean'].rank(ascending=False).loc[results_df['Method'] == method].iloc[0]
        
        avg_rank = (mae_rank + mape_rank + rmse_rank + r2_rank) / 4
        ranks[method] = avg_rank
    
    best_overall_method = min(ranks.keys(), key=lambda x: ranks[x])
    
    print(f"\nBEST OVERALL METHOD: {best_overall_method}")
    print(f"Average Rank: {ranks[best_overall_method]:.2f}")
    
    # Show top 3 methods
    print(f"\nTOP 3 METHODS BY AVERAGE RANK:")
    sorted_methods = sorted(ranks.items(), key=lambda x: x[1])
    for i, (method, rank) in enumerate(sorted_methods[:3], 1):
        row = results_df[results_df['Method'] == method].iloc[0]
        print(f"{i}. {method} (Avg Rank: {rank:.2f})")
        print(f"   MAE: {row['MAE_mean']:.4f}, MAPE: {row['MAPE_mean']:.2f}%, "
              f"RMSE: {row['RMSE_mean']:.4f}, R²: {row['R2_mean']:.4f}")
    
    # Demonstrate practical scaling
    demonstrate_scaling_example(scaler)
    
    print(f"\nResults saved to 'results/' directory")
    print("Files created:")
    print("  - complete_results.json: Full evaluation data")
    print("  - summary_results.csv: Summary metrics")
    print("  - analysis_report.txt: Detailed analysis")
    print("  - method_comparison.png: Bar charts comparison")
    print("  - performance_heatmap.png: Normalized performance heatmap")

if __name__ == "__main__":
    main()