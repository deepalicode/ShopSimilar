## 🚀 Live Demo

**Try ShopSimilar here:** https://shopsimilar.onrender.com

Explore products and discover similar product recommendations!
# ShopSimilar: Content-Based Product Recommendation Engine

A small web shop where you can browse products and, on every product page, see
**similar products** chosen automatically with **TF-IDF** and **cosine similarity**.

Based on the idea in the tutorial
[Simple Similar Products Recommendation Engine in Python](http://blog.untrod.com/2016/06/simple-similar-products-recommendation-engine-in-python.html),
rebuilt with modern libraries (pandas, scikit-learn, Flask).

---

## 1. How the recommendation works (the short version)

1. **Text per product.** For each product we join its name, category, brand,
   tags and description into one piece of text.
2. **TF-IDF.** We turn that text into a vector of numbers. A word gets a high
   weight if it appears often in *this* product but is rare across *all*
   products (e.g. "espresso" matters; "with" does not).
3. **Cosine similarity.** Two products are compared by the angle between their
   vectors: 1.0 means identical text, 0.0 means nothing in common.
4. **Recommend.** For the product you are viewing, we sort all other products by
   similarity and show the top 4, together with the words that explain the match.

All of this lives in one readable file: `recommender/engine.py`.

> **Why are scores like 0.10–0.20 and not 0.9?** Each product has a long text with
> many unique words, so even good matches share only part of their vocabulary.
> What matters is the **ranking**, not the absolute number.

---

## 2. Project structure

```
product-recommender/
├── app.py                  # Flask web app (routes)
├── requirements.txt        # Python dependencies
├── pytest.ini              # Test configuration
├── README.md               # This file
├── data/
│   └── products.csv        # 48 sample products in 8 categories
├── recommender/
│   ├── __init__.py
│   └── engine.py           # TF-IDF + cosine similarity engine
├── templates/              # HTML pages (Jinja2)
│   ├── base.html           # Shared layout: header, search, footer
│   ├── index.html          # Browse / search page
│   ├── product.html        # Product page + similar products
│   ├── _card.html          # Reusable product card
│   └── 404.html
├── static/css/
│   └── style.css           # All styling (plain CSS)
└── tests/
    ├── test_engine.py      # Tests for the recommender
    └── test_app.py         # Tests for the web routes
```

---

## 3. Installation and running (VS Code)

You need **Python 3.9 or newer** (check with `python --version`; on some systems
the command is `python3`).

1. **Open the folder in VS Code:** *File → Open Folder…* → choose `product-recommender`.
2. **Open a terminal:** *Terminal → New Terminal*.
3. **Create a virtual environment** (keeps this project's libraries separate):

   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   If VS Code asks *"We noticed a new environment…"*, click **Yes**.
   (On Windows PowerShell, if activation is blocked, run
   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.)

4. **Install the dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

5. **Start the app:**

   ```bash
   python app.py
   ```

6. **Open <http://127.0.0.1:5000>** in your browser. Press `Ctrl+C` in the
   terminal to stop the server.

### Run the tests

```bash
pytest
```

You should see `21 passed`.

---

## 4. Using the app

* **Browse** all 48 products on the home page.
* **Filter** by clicking a category chip, or use the search box and category dropdown.
* **Click a product** to see its details and the **4 most similar products**,
  each with a match score bar and a "Why" line listing the words that made them similar.
* **JSON API** (handy for experiments): <http://127.0.0.1:5000/api/recommend/1?n=5>

---

## 5. Features

* TF-IDF vectorisation with unigrams + bigrams, English stop-word removal and sublinear term frequency
* Cosine-similarity top-N recommendations (never recommends the product to itself)
* "Why was this recommended?" explanation using the highest-contributing terms
* Realistic 48-product dataset (laptops, phones, headphones, cameras, kitchen, fitness, furniture, accessories)
* Keyword search (all words must match) combined with category filtering
* Responsive, framework-free UI that works on phones too
* REST-style JSON endpoint
* Custom 404 page
* Input validation (clear error if the CSV is missing columns or has duplicate ids)
* 21 automated tests (engine + web routes)

---

## 6. Technologies

| Purpose | Tool |
|---|---|
| Language | Python 3 |
| Data handling | pandas, NumPy |
| TF-IDF and cosine similarity | scikit-learn |
| Web framework and templates | Flask + Jinja2 |
| Front end | HTML5 and CSS3 (no JavaScript needed) |
| Testing | pytest |

---

## 7. Customising it

* **Add products:** append rows to `data/products.csv` (keep unique `id` values) and restart the app.
* **Change what counts as "similar":** edit `_build_text()` in `recommender/engine.py`
  (for example, repeat `tags` more times to weigh them more).
* **Show more or fewer recommendations:** change `n=4` in `product_detail()` in `app.py`.

## 8. Ideas to extend it (good practice!)

* Add a price-range filter, or boost products with a similar price
* Show recently viewed products
* Replace TF-IDF with sentence embeddings and compare the results
* Store products in SQLite instead of a CSV file

## Troubleshooting

* **`ModuleNotFoundError`**: the virtual environment isn't active or you skipped step 4.
* **`Address already in use`**: another program uses port 5000. Change the last line of
  `app.py` to `create_app().run(debug=True, port=5001)`.
* **`python` not found**: try `python3`, or reinstall Python and tick "Add to PATH".
