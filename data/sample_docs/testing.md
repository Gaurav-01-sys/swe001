# Testing with pytest

## Basic Test
```python
def test_addition():
    assert 1 + 1 == 2
```

## Running Tests
```bash
pytest tests/ -v
pytest --cov=src tests/
```

## Fixtures
```python
import pytest

@pytest.fixture
def sample_data():
    return {"name": "test"}

def test_sample(sample_data):
    assert sample_data["name"] == "test"
```

## Best Practices for Coding Agents
- Write tests before or immediately after code changes
- Run the full test suite after modifications
- Use assert statements that give clear failure messages
- Prefer pytest over unittest for simplicity
