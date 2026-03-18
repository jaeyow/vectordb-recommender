"""Tests for the recommendation API."""

import pytest
from fastapi.testclient import TestClient

from src.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


def test_health_endpoint(client):
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "database" in data


def test_stats_endpoint(client):
    """Test stats endpoint."""
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert "n_users" in data
    assert "n_items" in data


def test_user_recommendations_not_found(client):
    """Test user recommendations for non-existent user."""
    response = client.get("/recommendations/user/nonexistent_user")
    assert response.status_code == 404


def test_item_recommendations_not_found(client):
    """Test similar items for non-existent item."""
    response = client.get("/recommendations/item/nonexistent_item")
    assert response.status_code == 404


def test_user_recommendations_limit_validation(client):
    """Test limit parameter validation."""
    # Limit too high
    response = client.get("/recommendations/user/user_1?limit=200")
    assert response.status_code == 422

    # Limit too low
    response = client.get("/recommendations/user/user_1?limit=0")
    assert response.status_code == 422


def test_item_recommendations_limit_validation(client):
    """Test limit parameter validation for similar items."""
    # Limit too high
    response = client.get("/recommendations/item/item_1?limit=200")
    assert response.status_code == 422

    # Limit too low
    response = client.get("/recommendations/item/item_1?limit=0")
    assert response.status_code == 422
