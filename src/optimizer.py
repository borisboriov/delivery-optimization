"""
Модуль оптимизации сети ПВЗ

Алгоритмы:
- Kernel Density Estimation (KDE) для интерполяции плотности спроса
- Жадный алгоритм + взвешенный центроид для размещения новых ПВЗ  
- Диаграмма Вороного для построения зон доставки
- Алгоритм Грэхема для выпуклой оболочки
"""

import numpy as np
from scipy import ndimage
from collections import defaultdict
from typing import List, Dict, Tuple, Any
import math


class DeliveryNetworkOptimizer:
    """
    Оптимизатор сети пунктов выдачи заказов.
    
    Решает задачу размещения новых ПВЗ и перераспределения зон доставки
    для минимизации издержек на "последнюю милю".
    """
    
    def __init__(self, input_data: Dict[str, Any]):
        """
        Args:
            input_data: Словарь с входными данными:
                - districts: массив районов
                - historical_orders: массив заказов
                - existing_pickup_points: массив существующих ПВЗ
                - task_parameters: параметры задачи
        """
        self.districts = input_data['districts']
        self.historical_orders = input_data['historical_orders']
        self.existing_points = input_data['existing_pickup_points']
        self.params = input_data['task_parameters']
        
        self._compute_bounds()
        
    def _compute_bounds(self) -> None:
        """Вычисление границ области на основе полигонов районов."""
        all_x, all_y = [], []
        for district in self.districts:
            for point in district['polygon']:
                all_x.append(point[0])
                all_y.append(point[1])
        
        self.x_min, self.x_max = min(all_x), max(all_x)
        self.y_min, self.y_max = min(all_y), max(all_y)
        
    def _point_in_polygon(self, x: float, y: float, polygon: List[List[float]]) -> bool:
        """Проверка принадлежности точки полигону (алгоритм Ray Casting)."""
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
            
        return inside
    
    def _point_in_any_district(self, x: float, y: float) -> bool:
        """Проверка, находится ли точка в любом из районов города."""
        for district in self.districts:
            if self._point_in_polygon(x, y, district['polygon']):
                return True
        return False
    
    def build_demand_density_map(self) -> Dict[str, Any]:
        """
        Построение карты плотности спроса методом Kernel Density Estimation.
        
        Returns:
            Словарь с картой плотности:
                - grid_bounds: границы сетки
                - resolution: разрешение сетки
                - density_matrix: матрица плотности (нормализованная 0-1)
        """
        resolution = self.params['interpolation_resolution']
        
        nx = int((self.x_max - self.x_min) / resolution)
        ny = int((self.y_max - self.y_min) / resolution)
        
        density_matrix = np.zeros((ny, nx))
        
        for order in self.historical_orders:
            x, y = order['delivery_point']
            ix = int((x - self.x_min) / resolution)
            iy = int((y - self.y_min) / resolution)
            
            if 0 <= ix < nx and 0 <= iy < ny:
                density_matrix[iy, ix] += 1
        
        # Гауссово сглаживание (KDE)
        sigma = 2.0
        density_smoothed = ndimage.gaussian_filter(density_matrix, sigma=sigma)
        
        max_val = density_smoothed.max()
        if max_val > 0:
            density_normalized = density_smoothed / max_val
        else:
            density_normalized = density_smoothed
            
        return {
            "grid_bounds": {
                "x_min": self.x_min, "x_max": self.x_max,
                "y_min": self.y_min, "y_max": self.y_max
            },
            "resolution": resolution,
            "density_matrix": np.round(density_normalized, 2).tolist()
        }
    
    def find_new_pickup_points(self, density_map: Dict) -> List[Dict]:
        """Поиск оптимальных локаций для новых ПВЗ."""
        new_count = self.params['new_pp_count']
        max_radius = self.params['max_delivery_radius']
        resolution = density_map['resolution']
        density_matrix = np.array(density_map['density_matrix'])
        ny, nx = density_matrix.shape
        
        # Поиск непокрытых заказов
        uncovered_orders = []
        for order in self.historical_orders:
            x, y = order['delivery_point']
            min_dist = min(
                math.sqrt((x - pp['location'][0])**2 + (y - pp['location'][1])**2)
                for pp in self.existing_points
            ) if self.existing_points else float('inf')
            
            if min_dist > max_radius * 0.7:
                uncovered_orders.append((x, y, min_dist))
        
        new_points = []
        placed_points = [(pp['location'][0], pp['location'][1]) for pp in self.existing_points]
        
        for n in range(new_count):
            # Фильтруем ещё непокрытые заказы
            still_uncovered = [
                (x, y) for (x, y, _) in uncovered_orders
                if all(math.sqrt((x - px)**2 + (y - py)**2) > max_radius for (px, py) in placed_points)
            ]
            
            if still_uncovered:
                # Центроид непокрытых заказов
                centroid_x = sum(p[0] for p in still_uncovered) / len(still_uncovered)
                centroid_y = sum(p[1] for p in still_uncovered) / len(still_uncovered)
                
                # Ищем лучшую позицию
                candidates = [(centroid_x, centroid_y)] + still_uncovered[:10]
                best_x, best_y, best_coverage = centroid_x, centroid_y, 0
                
                for (cx, cy) in candidates:
                    if not self._point_in_any_district(cx, cy):
                        continue
                    coverage = sum(1 for (ox, oy) in still_uncovered 
                                  if math.sqrt((ox - cx)**2 + (oy - cy)**2) <= max_radius)
                    if coverage > best_coverage:
                        best_coverage = coverage
                        best_x, best_y = cx, cy
            else:
                # Fallback: используем карту плотности
                uncovered_demand = density_matrix.copy()
                for (px, py) in placed_points:
                    for iy in range(ny):
                        for ix in range(nx):
                            cell_x = self.x_min + ix * resolution + resolution / 2
                            cell_y = self.y_min + iy * resolution + resolution / 2
                            dist = math.sqrt((cell_x - px)**2 + (cell_y - py)**2)
                            if dist < max_radius:
                                uncovered_demand[iy, ix] *= dist / max_radius
                
                max_iy, max_ix = np.unravel_index(np.argmax(uncovered_demand), uncovered_demand.shape)
                best_x = self.x_min + max_ix * resolution + resolution / 2
                best_y = self.y_min + max_iy * resolution + resolution / 2
            
            # Проверка валидности точки
            if not self._point_in_any_district(best_x, best_y):
                best_x, best_y = self._find_nearest_valid_point(best_x, best_y, resolution)
            
            new_points.append({"dp_id": f"N{n + 1}", "location": [round(best_x, 1), round(best_y, 1)]})
            placed_points.append((best_x, best_y))
        
        return new_points
    
    def _find_nearest_valid_point(self, x: float, y: float, step: float) -> Tuple[float, float]:
        """Поиск ближайшей точки внутри района."""
        for radius in range(1, 50):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if abs(dx) == radius or abs(dy) == radius:
                        test_x, test_y = x + dx * step, y + dy * step
                        if self._point_in_any_district(test_x, test_y):
                            return test_x, test_y
        return x, y
    
    def build_delivery_zones(self, new_points: List[Dict]) -> List[Dict]:
        """Построение зон доставки (диаграмма Вороного с ограничением радиуса)."""
        max_radius = self.params['max_delivery_radius']
        resolution = self.params['interpolation_resolution']
        
        # Все ПВЗ
        all_points = [(pp['location'], pp['dp_id']) for pp in self.existing_points]
        all_points += [(pp['location'], pp['dp_id']) for pp in new_points]
        
        nx = int((self.x_max - self.x_min) / resolution)
        ny = int((self.y_max - self.y_min) / resolution)
        
        # Присваиваем ячейки ближайшему ПВЗ
        zone_map = {}
        for iy in range(ny):
            for ix in range(nx):
                cell_x = self.x_min + ix * resolution + resolution / 2
                cell_y = self.y_min + iy * resolution + resolution / 2
                
                if not self._point_in_any_district(cell_x, cell_y):
                    continue
                
                min_dist, nearest_id = float('inf'), None
                for (loc, dp_id) in all_points:
                    dist = math.sqrt((cell_x - loc[0])**2 + (cell_y - loc[1])**2)
                    if dist < min_dist and dist <= max_radius:
                        min_dist, nearest_id = dist, dp_id
                
                if nearest_id:
                    zone_map[(ix, iy)] = nearest_id
        
        # Группируем ячейки по ПВЗ
        zones = defaultdict(list)
        for (ix, iy), dp_id in zone_map.items():
            zones[dp_id].append((self.x_min + ix * resolution, self.y_min + iy * resolution))
        
        # Подсчёт заказов
        order_counts = defaultdict(int)
        for order in self.historical_orders:
            x, y = order['delivery_point']
            min_dist, nearest_id = float('inf'), None
            for (loc, dp_id) in all_points:
                dist = math.sqrt((x - loc[0])**2 + (y - loc[1])**2)
                if dist < min_dist and dist <= max_radius:
                    min_dist, nearest_id = dist, dp_id
            if nearest_id:
                order_counts[nearest_id] += 1
        
        # Формируем результат
        result = []
        for (loc, dp_id) in all_points:
            cells = zones.get(dp_id, [])
            polygon = self._cells_to_polygon(cells, resolution) if cells else []
            result.append({
                "dp_id": dp_id,
                "polygon": polygon,
                "estimated_orders": order_counts.get(dp_id, 0)
            })
        
        return result
    
    def _cells_to_polygon(self, cells: List[Tuple], resolution: float) -> List[List[float]]:
        """Преобразование ячеек в полигон (выпуклая оболочка)."""
        points = set()
        for (cx, cy) in cells:
            points.update([(cx, cy), (cx + resolution, cy), 
                          (cx, cy + resolution), (cx + resolution, cy + resolution)])
        
        hull = self._convex_hull(list(points))
        return [[round(p[0], 1), round(p[1], 1)] for p in hull]
    
    def _convex_hull(self, points: List[Tuple]) -> List[Tuple]:
        """Алгоритм Грэхема для выпуклой оболочки."""
        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        
        points = sorted(set(points))
        if len(points) <= 1:
            return points
        
        lower = []
        for p in points:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        
        upper = []
        for p in reversed(points):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        
        return lower[:-1] + upper[:-1]
    
    def calculate_metrics(self, delivery_zones: List[Dict]) -> Dict[str, float]:
        """Расчёт метрик эффективности."""
        max_radius = self.params['max_delivery_radius']
        
        # Координаты всех ПВЗ
        all_points = {pp['dp_id']: pp['location'] for pp in self.existing_points}
        for zone in delivery_zones:
            if zone['dp_id'].startswith('N') and zone['polygon']:
                xs = [p[0] for p in zone['polygon']]
                ys = [p[1] for p in zone['polygon']]
                all_points[zone['dp_id']] = [sum(xs)/len(xs), sum(ys)/len(ys)]
        
        # Среднее расстояние и покрытие
        total_dist, covered = 0, 0
        for order in self.historical_orders:
            x, y = order['delivery_point']
            min_dist = min(
                math.sqrt((x - loc[0])**2 + (y - loc[1])**2)
                for loc in all_points.values()
            )
            if min_dist <= max_radius:
                total_dist += min_dist
                covered += 1
        
        avg_distance = total_dist / covered if covered else 0
        coverage = covered / len(self.historical_orders) if self.historical_orders else 0
        
        # Дисбаланс нагрузки
        order_counts = [z['estimated_orders'] for z in delivery_zones]
        if order_counts and np.mean(order_counts) > 0:
            load_imbalance = np.std(order_counts) / np.mean(order_counts)
        else:
            load_imbalance = 0
        
        return {
            "avg_delivery_distance": round(avg_distance, 1),
            "coverage_efficiency": round(coverage, 2),
            "load_imbalance": round(load_imbalance, 2)
        }
    
    def optimize(self) -> Dict[str, Any]:
        """Основной метод - запуск полного цикла оптимизации."""
        density_map = self.build_demand_density_map()
        new_points = self.find_new_pickup_points(density_map)
        delivery_zones = self.build_delivery_zones(new_points)
        metrics = self.calculate_metrics(delivery_zones)
        
        return {
            "demand_density_map": density_map,
            "new_delivery_points": new_points,
            "delivery_zones": delivery_zones,
            "metrics": metrics
        }
