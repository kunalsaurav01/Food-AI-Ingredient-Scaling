import json
import re
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
import itertools
import random
from abc import ABC, abstractmethod

class IngredientParser:
    """Parse ingredient quantities from various string formats"""
    
    @staticmethod
    def parse_quantity(quantity_str: str) -> float:
        """
        Parse quantity string and return numeric value
        Handles formats like: '200g', '2 tbsp', '1/2 tsp', '1 medium'
        """
        if not quantity_str or quantity_str.strip() == '':
            return 0.0
            
        quantity_str = quantity_str.strip().lower()
        
        # Handle fractions like '1/2', '3/4'
        fraction_pattern = r'(\d+)/(\d+)'
        fraction_match = re.search(fraction_pattern, quantity_str)
        if fraction_match:
            numerator = float(fraction_match.group(1))
            denominator = float(fraction_match.group(2))
            fraction_value = numerator / denominator
            # Replace fraction with decimal
            quantity_str = re.sub(fraction_pattern, str(fraction_value), quantity_str)
        
        # Extract numeric part (including decimals)
        numeric_pattern = r'(\d+\.?\d*)'
        match = re.search(numeric_pattern, quantity_str)
        
        if match:
            return float(match.group(1))
        else:
            # If no numeric value found, return 1 (for items like "1 medium onion")
            return 1.0

class ScalingMethod(ABC):
    """Abstract base class for scaling methods"""
    
    @abstractmethod
    def scale(self, serving1: int, qty1: float, serving2: int, qty2: float, target_serving: int) -> float:
        """Scale ingredient quantity to target serving size"""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return the name of the scaling method"""
        pass

class LinearScalingMethod(ScalingMethod):
    """Linear interpolation/extrapolation scaling method"""
    
    def scale(self, serving1: int, qty1: float, serving2: int, qty2: float, target_serving: int) -> float:
        """
        Linear scaling: assumes quantities scale linearly with serving size
        Formula: qty = a * serving + b
        """
        if serving1 == serving2:
            return qty1
        
        # Calculate slope and intercept
        slope = (qty2 - qty1) / (serving2 - serving1)
        intercept = qty1 - slope * serving1
        
        # Calculate target quantity
        target_qty = slope * target_serving + intercept
        
        # Ensure non-negative quantities
        return max(0, target_qty)
    
    def get_name(self) -> str:
        return "Linear Scaling"

class RatioScalingMethod(ScalingMethod):
    """Ratio-based scaling method"""
    
    def scale(self, serving1: int, qty1: float, serving2: int, qty2: float, target_serving: int) -> float:
        """
        Ratio scaling: uses the average ratio between quantities and servings
        """
        if qty1 == 0 and qty2 == 0:
            return 0
        
        if qty1 == 0:
            # Use only second data point
            ratio = qty2 / serving2
        elif qty2 == 0:
            # Use only first data point
            ratio = qty1 / serving1
        else:
            # Average the ratios
            ratio1 = qty1 / serving1
            ratio2 = qty2 / serving2
            ratio = (ratio1 + ratio2) / 2
        
        return ratio * target_serving
    
    def get_name(self) -> str:
        return "Ratio Scaling"

class PowerScalingMethod(ScalingMethod):
    """Power law scaling method"""
    
    def scale(self, serving1: int, qty1: float, serving2: int, qty2: float, target_serving: int) -> float:
        """
        Power scaling: assumes qty = a * serving^b
        """
        if qty1 <= 0 or qty2 <= 0 or serving1 <= 0 or serving2 <= 0:
            # Fallback to linear scaling for edge cases
            linear_method = LinearScalingMethod()
            return linear_method.scale(serving1, qty1, serving2, qty2, target_serving)
        
        if serving1 == serving2:
            return qty1
        
        # Calculate power coefficient: b = log(qty2/qty1) / log(serving2/serving1)
        try:
            b = np.log(qty2 / qty1) / np.log(serving2 / serving1)
            # Calculate scaling constant: a = qty1 / serving1^b
            a = qty1 / (serving1 ** b)
            
            # Calculate target quantity
            target_qty = a * (target_serving ** b)
            
            return max(0, target_qty)
        except:
            # Fallback to linear scaling if calculation fails
            linear_method = LinearScalingMethod()
            return linear_method.scale(serving1, qty1, serving2, qty2, target_serving)
    
    def get_name(self) -> str:
        return "Power Law Scaling"

class WeightedAverageScalingMethod(ScalingMethod):
    """Weighted average of linear and ratio methods"""
    
    def __init__(self, linear_weight: float = 0.6, ratio_weight: float = 0.4):
        self.linear_weight = linear_weight
        self.ratio_weight = ratio_weight
        self.linear_method = LinearScalingMethod()
        self.ratio_method = RatioScalingMethod()
    
    def scale(self, serving1: int, qty1: float, serving2: int, qty2: float, target_serving: int) -> float:
        """
        Weighted combination of linear and ratio scaling
        """
        linear_result = self.linear_method.scale(serving1, qty1, serving2, qty2, target_serving)
        ratio_result = self.ratio_method.scale(serving1, qty1, serving2, qty2, target_serving)
        
        return (self.linear_weight * linear_result + self.ratio_weight * ratio_result)
    
    def get_name(self) -> str:
        return f"Weighted Average (Linear: {self.linear_weight}, Ratio: {self.ratio_weight})"

class IngredientScaler:
    """Main class for ingredient quantity scaling"""
    
    def __init__(self, json_file_path: str = None, json_data: Dict = None):
        if json_data:
            self.data = json_data
        elif json_file_path:
            with open(json_file_path, 'r') as f:
                self.data = json.load(f)
        else:
            raise ValueError("Either json_file_path or json_data must be provided")
        
        self.parser = IngredientParser()
        self.methods = [
            LinearScalingMethod(),
            RatioScalingMethod(), 
            PowerScalingMethod(),
            WeightedAverageScalingMethod(0.7, 0.3),
            WeightedAverageScalingMethod(0.5, 0.5)
        ]
    
    def get_recipe_names(self) -> List[str]:
        """Get list of recipe names"""
        return list(self.data.keys())
    
    def get_ingredients_for_recipe(self, recipe_name: str) -> List[str]:
        """Get list of ingredients for a recipe"""
        if recipe_name not in self.data:
            return []
        
        # Get ingredients from the first serving size
        first_serving = list(self.data[recipe_name].keys())[0]
        return list(self.data[recipe_name][first_serving].keys())
    
    def get_quantity(self, recipe_name: str, serving_size: int, ingredient: str) -> float:
        """Get parsed quantity for specific recipe, serving size, and ingredient"""
        serving_key = f"serving_{serving_size}"
        if (recipe_name in self.data and 
            serving_key in self.data[recipe_name] and 
            ingredient in self.data[recipe_name][serving_key]):
            
            quantity_str = self.data[recipe_name][serving_key][ingredient]
            return self.parser.parse_quantity(quantity_str)
        
        return 0.0
    
    def scale_ingredient(self, recipe_name: str, ingredient: str, 
                        source_serving1: int, source_serving2: int, 
                        target_serving: int, method: ScalingMethod) -> float:
        """Scale a single ingredient using specified method"""
        
        qty1 = self.get_quantity(recipe_name, source_serving1, ingredient)
        qty2 = self.get_quantity(recipe_name, source_serving2, ingredient)
        
        return method.scale(source_serving1, qty1, source_serving2, qty2, target_serving)
    
    def scale_recipe(self, recipe_name: str, source_serving1: int, source_serving2: int,
                    target_serving: int, method: ScalingMethod) -> Dict[str, float]:
        """Scale entire recipe using specified method"""
        
        ingredients = self.get_ingredients_for_recipe(recipe_name)
        scaled_recipe = {}
        
        for ingredient in ingredients:
            scaled_quantity = self.scale_ingredient(
                recipe_name, ingredient, source_serving1, source_serving2, 
                target_serving, method
            )
            scaled_recipe[ingredient] = scaled_quantity
        
        return scaled_recipe

class EvaluationMetrics:
    """Evaluation metrics for scaling methods"""
    
    @staticmethod
    def mean_absolute_error(actual: List[float], predicted: List[float]) -> float:
        """Calculate Mean Absolute Error"""
        if len(actual) != len(predicted):
            raise ValueError("Actual and predicted lists must have same length")
        
        errors = [abs(a - p) for a, p in zip(actual, predicted)]
        return sum(errors) / len(errors) if errors else 0.0
    
    @staticmethod
    def mean_absolute_percentage_error(actual: List[float], predicted: List[float]) -> float:
        """Calculate Mean Absolute Percentage Error"""
        if len(actual) != len(predicted):
            raise ValueError("Actual and predicted lists must have same length")
        
        errors = []
        for a, p in zip(actual, predicted):
            if a != 0:
                errors.append(abs((a - p) / a) * 100)
            elif p != 0:
                errors.append(100)  # 100% error when actual is 0 but predicted is not
            # If both are 0, error is 0, so we don't add anything
        
        return sum(errors) / len(errors) if errors else 0.0
    
    @staticmethod
    def root_mean_square_error(actual: List[float], predicted: List[float]) -> float:
        """Calculate Root Mean Square Error"""
        if len(actual) != len(predicted):
            raise ValueError("Actual and predicted lists must have same length")
        
        squared_errors = [(a - p) ** 2 for a, p in zip(actual, predicted)]
        mse = sum(squared_errors) / len(squared_errors) if squared_errors else 0.0
        return np.sqrt(mse)
    
    @staticmethod
    def r_squared(actual: List[float], predicted: List[float]) -> float:
        """Calculate R-squared (coefficient of determination)"""
        if len(actual) != len(predicted) or len(actual) == 0:
            return 0.0
        
        actual_mean = sum(actual) / len(actual)
        ss_tot = sum([(a - actual_mean) ** 2 for a in actual])
        ss_res = sum([(a - p) ** 2 for a, p in zip(actual, predicted)])
        
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        
        return 1 - (ss_res / ss_tot)

class Evaluator:
    """Evaluate scaling methods"""
    
    def __init__(self, scaler: IngredientScaler):
        self.scaler = scaler
        self.metrics = EvaluationMetrics()
    
    def evaluate_method_single_recipe(self, recipe_name: str, method: ScalingMethod, 
                                    source_servings: Tuple[int, int], 
                                    target_servings: List[int]) -> Dict[str, float]:
        """Evaluate a single method on a single recipe"""
        
        all_actual = []
        all_predicted = []
        
        ingredients = self.scaler.get_ingredients_for_recipe(recipe_name)
        
        for target_serving in target_servings:
            for ingredient in ingredients:
                # Get actual quantity
                actual_qty = self.scaler.get_quantity(recipe_name, target_serving, ingredient)
                
                # Get predicted quantity
                predicted_qty = self.scaler.scale_ingredient(
                    recipe_name, ingredient, source_servings[0], source_servings[1],
                    target_serving, method
                )
                
                all_actual.append(actual_qty)
                all_predicted.append(predicted_qty)
        
        # Calculate metrics
        results = {
            'MAE': self.metrics.mean_absolute_error(all_actual, all_predicted),
            'MAPE': self.metrics.mean_absolute_percentage_error(all_actual, all_predicted),
            'RMSE': self.metrics.root_mean_square_error(all_actual, all_predicted),
            'R2': self.metrics.r_squared(all_actual, all_predicted),
            'sample_size': len(all_actual)
        }
        
        return results
    
    def evaluate_method_all_recipes(self, method: ScalingMethod, num_trials: int = 10) -> Dict[str, Any]:
        """Evaluate a method across all recipes with random source serving selections"""
        
        all_results = []
        recipe_names = self.scaler.get_recipe_names()
        
        for trial in range(num_trials):
            trial_actual = []
            trial_predicted = []
            
            for recipe_name in recipe_names:
                # Randomly select 2 source servings
                available_servings = [1, 2, 3, 4]
                source_servings = random.sample(available_servings, 2)
                target_servings = [s for s in available_servings if s not in source_servings]
                
                # Evaluate this combination
                ingredients = self.scaler.get_ingredients_for_recipe(recipe_name)
                
                for target_serving in target_servings:
                    for ingredient in ingredients:
                        # Get actual quantity
                        actual_qty = self.scaler.get_quantity(recipe_name, target_serving, ingredient)
                        
                        # Get predicted quantity
                        predicted_qty = self.scaler.scale_ingredient(
                            recipe_name, ingredient, source_servings[0], source_servings[1],
                            target_serving, method
                        )
                        
                        trial_actual.append(actual_qty)
                        trial_predicted.append(predicted_qty)
            
            # Calculate metrics for this trial
            trial_results = {
                'MAE': self.metrics.mean_absolute_error(trial_actual, trial_predicted),
                'MAPE': self.metrics.mean_absolute_percentage_error(trial_actual, trial_predicted),
                'RMSE': self.metrics.root_mean_square_error(trial_actual, trial_predicted),
                'R2': self.metrics.r_squared(trial_actual, trial_predicted)
            }
            
            all_results.append(trial_results)
        
        # Calculate summary statistics
        summary = {}
        for metric in ['MAE', 'MAPE', 'RMSE', 'R2']:
            values = [result[metric] for result in all_results]
            summary[f'{metric}_mean'] = np.mean(values)
            summary[f'{metric}_std'] = np.std(values)
            summary[f'{metric}_min'] = np.min(values)
            summary[f'{metric}_max'] = np.max(values)
        
        return {
            'summary': summary,
            'individual_trials': all_results,
            'method_name': method.get_name()
        }
    
    def comprehensive_evaluation(self, num_trials: int = 20) -> Dict[str, Any]:
        """Run comprehensive evaluation of all methods"""
        
        results = {}
        
        for method in self.scaler.methods:
            print(f"Evaluating {method.get_name()}...")
            results[method.get_name()] = self.evaluate_method_all_recipes(method, num_trials)
        
        return results

def main():
    """Main function to run the complete evaluation"""
    
    # Sample data (replace with actual JSON file path when available)
    sample_data = {
        "paneer_butter_masala": {
            "serving_1": {"paneer": "200g", "onion": "1 medium", "tomato": "2 medium"},
            "serving_2": {"paneer": "400g", "onion": "2 medium", "tomato": "4 medium"},
            "serving_3": {"paneer": "600g", "onion": "3 medium", "tomato": "6 medium"},
            "serving_4": {"paneer": "800g", "onion": "4 medium", "tomato": "8 medium"}
        }
    }
    
    # Initialize scaler
    scaler = IngredientScaler(json_data=sample_data)
    
    # Initialize evaluator
    evaluator = Evaluator(scaler)
    
    # Run comprehensive evaluation
    results = evaluator.comprehensive_evaluation(num_trials=20)
    
    # Print results
    print("\n" + "="*80)
    print("COMPREHENSIVE EVALUATION RESULTS")
    print("="*80)
    
    for method_name, method_results in results.items():
        print(f"\n{method_name}:")
        print("-" * (len(method_name) + 1))
        summary = method_results['summary']
        
        print(f"  Mean Absolute Error (MAE):")
        print(f"    Mean: {summary['MAE_mean']:.4f} ± {summary['MAE_std']:.4f}")
        print(f"    Range: [{summary['MAE_min']:.4f}, {summary['MAE_max']:.4f}]")
        
        print(f"  Mean Absolute Percentage Error (MAPE):")
        print(f"    Mean: {summary['MAPE_mean']:.2f}% ± {summary['MAPE_std']:.2f}%")
        print(f"    Range: [{summary['MAPE_min']:.2f}%, {summary['MAPE_max']:.2f}%]")
        
        print(f"  Root Mean Square Error (RMSE):")
        print(f"    Mean: {summary['RMSE_mean']:.4f} ± {summary['RMSE_std']:.4f}")
        print(f"    Range: [{summary['RMSE_min']:.4f}, {summary['RMSE_max']:.4f}]")
        
        print(f"  R-squared (R²):")
        print(f"    Mean: {summary['R2_mean']:.4f} ± {summary['R2_std']:.4f}")
        print(f"    Range: [{summary['R2_min']:.4f}, {summary['R2_max']:.4f}]")
    
    # Find best method
    best_method = min(results.keys(), key=lambda x: results[x]['summary']['MAE_mean'])
    print(f"\n{'='*80}")
    print(f"BEST PERFORMING METHOD: {best_method}")
    print(f"{'='*80}")
    
    return results

if __name__ == "__main__":
    main()