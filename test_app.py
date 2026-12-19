"""Tests for the Flask routes. Run with:  pytest"""

import pytest

from app import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page_lists_products(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"AeroBook 14" in response.data
    assert b"All products" in response.data


def test_search_filters_results(client):
    response = client.get("/?q=espresso")
    assert response.status_code == 200
    assert b"BrewMaster Espresso Machine" in response.data
    assert b"AeroBook 14" not in response.data


def test_category_filter(client):
    response = client.get("/?category=Cameras")
    assert response.status_code == 200
    assert b"ProShot Mirrorless Camera" in response.data
    assert b"AeroBook 14" not in response.data


def test_empty_search_shows_message(client):
    response = client.get("/?q=zzzznothing")
    assert response.status_code == 200
    assert b"No products matched" in response.data


def test_product_page_shows_similar_products(client):
    response = client.get("/product/2")
    assert response.status_code == 200
    assert b"TitanForge 16 Gaming Laptop" in response.data
    assert b"Similar products you might like" in response.data
    assert response.data.count(b'class="card"') == 4


def test_unknown_product_returns_404(client):
    response = client.get("/product/9999")
    assert response.status_code == 404
    assert b"doesn't exist" in response.data


def test_api_returns_json(client):
    response = client.get("/api/recommend/1?n=3")
    assert response.status_code == 200
    data = response.get_json()
    assert data["product_id"] == 1
    assert len(data["recommendations"]) == 3
    assert "score" in data["recommendations"][0]


def test_api_unknown_product_404(client):
    response = client.get("/api/recommend/9999")
    assert response.status_code == 404
    assert "error" in response.get_json()


def test_api_limits_n(client):
    response = client.get("/api/recommend/1?n=500")
    assert len(response.get_json()["recommendations"]) == 12
