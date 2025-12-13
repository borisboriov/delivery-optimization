# Оптимизация сети ПВЗ

Алгоритм оптимизации размещения пунктов выдачи заказов для курьерской службы.

## Задача

- Анализ плотности спроса (KDE)
- Размещение новых ПВЗ (жадный алгоритм)
- Построение зон доставки (диаграмма Вороного)
- Расчёт метрик эффективности

## Установка

```bash
git clone <repo_url>
cd delivery_optimization
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск

```bash
python main.py                      # тестовые данные
python main.py -i data/input.json   # свои данные  
python main.py -v                   # с визуализацией
```

## Алгоритмы

| Задача | Алгоритм |
|--------|----------|
| Плотность спроса | Kernel Density Estimation (Gaussian) |
| Размещение ПВЗ | Greedy + Weighted Centroid |
| Зоны доставки | Voronoi Diagram |
| Полигоны | Graham Scan (Convex Hull) |
| Point-in-Polygon | Ray Casting |
