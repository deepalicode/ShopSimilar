"""
Flask web app for the content-based product recommender.

Run with:   python app.py
Then open:  http://127.0.0.1:5000
"""

from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request

from recommender import ProductRecommender

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "products.csv"

# Emoji shown instead of product photos (keeps the project dependency-free).
CATEGORY_ICONS = {
    "Laptops": "💻",
    "Phones": "📱",
    "Headphones": "🎧",
    "Cameras": "📷",
    "Kitchen": "🍳",
    "Fitness": "🏋️",
    "Furniture": "🛋️",
    "Accessories": "🖱️",
}


def create_app(csv_path: Path = DATA_FILE) -> Flask:
    """Application factory (also makes the app easy to test)."""
    app = Flask(__name__)

    # Build the TF-IDF model once, when the server starts.
    recommender = ProductRecommender(csv_path)

    @app.context_processor
    def inject_helpers():
        return {
            "icon_for": lambda category: CATEGORY_ICONS.get(category, "📦"),
            "categories": recommender.categories(),
        }

    @app.route("/")
    def index():
        query = request.args.get("q", "").strip()
        category = request.args.get("category", "").strip()
        products = recommender.list_products(query=query, category=category)
        return render_template(
            "index.html",
            products=products,
            query=query,
            selected_category=category,
        )

    @app.route("/product/<int:product_id>")
    def product_detail(product_id: int):
        product = recommender.get_product(product_id)
        if product is None:
            abort(404)
        similar = recommender.recommend(product_id, n=4)
        return render_template("product.html", product=product, similar=similar)

    @app.route("/api/recommend/<int:product_id>")
    def api_recommend(product_id: int):
        """JSON endpoint:  /api/recommend/1?n=5"""
        if recommender.get_product(product_id) is None:
            return jsonify(error=f"product {product_id} not found"), 404
        n = request.args.get("n", default=4, type=int)
        n = max(1, min(n, 12))  # keep it between 1 and 12
        return jsonify(product_id=product_id, recommendations=recommender.recommend(product_id, n))

    @app.errorhandler(404)
    def not_found(_error):
        return render_template("404.html"), 404

    return app

app = create_app()

if __name__ == "__main__":
    create_app().run(debug=True)
