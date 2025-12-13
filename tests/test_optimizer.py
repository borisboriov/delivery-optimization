import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.optimizer import DeliveryNetworkOptimizer


@pytest.fixture
def sample_data():
    return {
        "districts": [{"id": 1, "name": "Test", "polygon": [[0,0], [100,0], [100,100], [0,100], [0,0]]}],
        "historical_orders": [
            {"order_id": 1, "delivery_point": [20, 20], "weight": 1.0},
            {"order_id": 2, "delivery_point": [80, 80], "weight": 1.0},
        ],
        "existing_pickup_points": [{"dp_id": "PP1", "location": [50, 50], "capacity": 100}],
        "task_parameters": {"new_pp_count": 1, "max_delivery_radius": 50, "interpolation_resolution": 10}
    }


class TestOptimizer:
    def test_init(self, sample_data):
        opt = DeliveryNetworkOptimizer(sample_data)
        assert opt.x_min == 0 and opt.x_max == 100
    
    def test_point_in_polygon(self, sample_data):
        opt = DeliveryNetworkOptimizer(sample_data)
        assert opt._point_in_polygon(50, 50, sample_data['districts'][0]['polygon'])
        assert not opt._point_in_polygon(150, 50, sample_data['districts'][0]['polygon'])
    
    def test_density_map(self, sample_data):
        opt = DeliveryNetworkOptimizer(sample_data)
        dm = opt.build_demand_density_map()
        assert "density_matrix" in dm
        assert dm['resolution'] == 10
    
    def test_new_points(self, sample_data):
        opt = DeliveryNetworkOptimizer(sample_data)
        dm = opt.build_demand_density_map()
        new_pts = opt.find_new_pickup_points(dm)
        assert len(new_pts) == 1
        assert new_pts[0]['dp_id'] == 'N1'
    
    def test_full_optimize(self, sample_data):
        opt = DeliveryNetworkOptimizer(sample_data)
        result = opt.optimize()
        assert all(k in result for k in ['demand_density_map', 'new_delivery_points', 'delivery_zones', 'metrics'])
        assert 0 <= result['metrics']['coverage_efficiency'] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
