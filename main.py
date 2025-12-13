"""
Точка входа для запуска оптимизации сети ПВЗ.

Использование:
    python main.py                        # тестовые данные
    python main.py -i data/input.json     # свои данные
    python main.py -v                     # с визуализацией
"""

import argparse
import json
from pathlib import Path

from src.optimizer import DeliveryNetworkOptimizer
from src.visualizer import visualize_results, print_report


def load_sample_data() -> dict:
    """Загрузка тестовых данных."""
    sample_path = Path(__file__).parent / "data" / "sample_input.json"
    with open(sample_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Оптимизация сети ПВЗ")
    parser.add_argument("-i", "--input", type=str, help="Путь к JSON с входными данными")
    parser.add_argument("-o", "--output", type=str, default="output/result.json", help="Путь для результата")
    parser.add_argument("-v", "--visualize", action="store_true", help="Создать визуализацию")
    args = parser.parse_args()
    
    # Загрузка данных
    if args.input:
        with open(args.input, 'r', encoding='utf-8') as f:
            input_data = json.load(f)
        print(f"✓ Загружены данные: {args.input}")
    else:
        input_data = load_sample_data()
        print("✓ Используются тестовые данные")
    
    # Оптимизация
    print("⏳ Запуск оптимизации...")
    optimizer = DeliveryNetworkOptimizer(input_data)
    result = optimizer.optimize()
    
    # Отчёт
    print_report(input_data, result)
    
    # Сохранение
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Результат: {output_path}")
    
    # Визуализация
    if args.visualize:
        viz_path = output_path.parent / "visualization.png"
        visualize_results(input_data, result, save_path=str(viz_path))
        print(f"📊 Визуализация: {viz_path}")


if __name__ == "__main__":
    main()
