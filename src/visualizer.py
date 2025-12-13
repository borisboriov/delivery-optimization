"""Модуль визуализации результатов оптимизации"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import Dict, Any, Optional


def visualize_results(input_data: Dict, result: Dict, 
                      save_path: Optional[str] = None, show: bool = False) -> plt.Figure:
    """Визуализация результатов оптимизации (3 графика)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    bounds = result['demand_density_map']['grid_bounds']
    
    # 1. Карта плотности
    ax1 = axes[0]
    ax1.set_title('Карта плотности спроса', fontsize=12, fontweight='bold')
    density = np.array(result['demand_density_map']['density_matrix'])
    im = ax1.imshow(density, extent=[bounds['x_min'], bounds['x_max'], 
                                      bounds['y_min'], bounds['y_max']],
                    origin='lower', cmap='YlOrRd', alpha=0.7)
    plt.colorbar(im, ax=ax1, label='Плотность')
    
    for d in input_data['districts']:
        xs, ys = zip(*d['polygon'])
        ax1.plot(xs, ys, 'b-', linewidth=2)
    
    order_xs = [o['delivery_point'][0] for o in input_data['historical_orders']]
    order_ys = [o['delivery_point'][1] for o in input_data['historical_orders']]
    ax1.scatter(order_xs, order_ys, c='red', s=30, marker='x', label='Заказы')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Расположение ПВЗ
    ax2 = axes[1]
    ax2.set_title('Расположение ПВЗ', fontsize=12, fontweight='bold')
    
    for d in input_data['districts']:
        xs, ys = zip(*d['polygon'])
        ax2.plot(xs, ys, 'b-', linewidth=2)
        ax2.fill(xs, ys, alpha=0.1, color='blue')
    
    max_r = input_data['task_parameters']['max_delivery_radius']
    
    for pp in input_data['existing_pickup_points']:
        x, y = pp['location']
        ax2.scatter(x, y, c='green', s=200, marker='s', zorder=5)
        ax2.annotate(pp['dp_id'], (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax2.add_patch(plt.Circle((x, y), max_r, fill=False, color='green', linestyle='--', alpha=0.5))
    
    for pp in result['new_delivery_points']:
        x, y = pp['location']
        ax2.scatter(x, y, c='orange', s=200, marker='*', zorder=5)
        ax2.annotate(pp['dp_id'], (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8, fontweight='bold')
        ax2.add_patch(plt.Circle((x, y), max_r, fill=False, color='orange', linestyle='--', alpha=0.5))
    
    ax2.scatter(order_xs, order_ys, c='red', s=30, marker='x', alpha=0.7)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.legend(handles=[
        Line2D([0], [0], marker='s', color='w', markerfacecolor='green', markersize=12, label='Существующие ПВЗ'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='orange', markersize=15, label='Новые ПВЗ'),
        Line2D([0], [0], marker='x', color='red', markersize=8, linestyle='None', label='Заказы')
    ])
    
    # 3. Зоны доставки
    ax3 = axes[2]
    ax3.set_title('Зоны доставки (Вороной)', fontsize=12, fontweight='bold')
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
    
    for i, zone in enumerate(result['delivery_zones']):
        if zone['polygon']:
            xs = [p[0] for p in zone['polygon']] + [zone['polygon'][0][0]]
            ys = [p[1] for p in zone['polygon']] + [zone['polygon'][0][1]]
            ax3.fill(xs, ys, alpha=0.4, color=colors[i % len(colors)],
                    label=f"{zone['dp_id']} ({zone['estimated_orders']} зак.)")
            ax3.plot(xs, ys, color=colors[i % len(colors)], linewidth=2)
    
    for pp in input_data['existing_pickup_points']:
        ax3.scatter(*pp['location'], c='green', s=150, marker='s', zorder=5, edgecolors='black')
    for pp in result['new_delivery_points']:
        ax3.scatter(*pp['location'], c='orange', s=200, marker='*', zorder=5, edgecolors='black')
    
    ax3.set_aspect('equal')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()
    return fig


def print_report(input_data: Dict, result: Dict) -> None:
    """Вывод отчёта в консоль."""
    print("=" * 60)
    print("ОТЧЁТ ПО ОПТИМИЗАЦИИ СЕТИ ПВЗ")
    print("=" * 60)
    
    print(f"\n📊 ВХОДНЫЕ ДАННЫЕ:")
    print(f"   Районов: {len(input_data['districts'])}")
    print(f"   Заказов: {len(input_data['historical_orders'])}")
    print(f"   Существующих ПВЗ: {len(input_data['existing_pickup_points'])}")
    print(f"   Новых ПВЗ: {input_data['task_parameters']['new_pp_count']}")
    
    print(f"\n📍 НОВЫЕ ПВЗ:")
    for pp in result['new_delivery_points']:
        print(f"   {pp['dp_id']}: {pp['location']}")
    
    print(f"\n🗺️ ЗОНЫ ДОСТАВКИ:")
    for z in result['delivery_zones']:
        print(f"   {z['dp_id']}: {z['estimated_orders']} заказов")
    
    m = result['metrics']
    print(f"\n📈 МЕТРИКИ:")
    print(f"   Среднее расстояние: {m['avg_delivery_distance']}")
    print(f"   Покрытие: {m['coverage_efficiency']*100:.0f}%")
    print(f"   Дисбаланс: {m['load_imbalance']:.2f}")
    print("=" * 60)
