"""Build the E7 domain-adaptation set: Olist question/SQL pairs for fine-tuning (PROJECT_PLAN.md section 3).

Pairs come from a fixed set of question families (AI-drafted, reviewed by the author) filled with real values from the
database (states, categories, years, ...), each with 2 or 3 wordings. A pair is kept only if its SQL executes and returns rows. Pairs that overlap the
dev or frozen test questions are dropped. The test file is read only by this overlap check (counts are printed, no
question text), never to decide what to write.

    python data_prep/build_olist_pairs.py            # writes data/olist/olist_train_pairs.jsonl (+ review file)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from turingsql.benchmark import OLIST_DIR, load_questions  # noqa: E402
from turingsql.eval.execution import run_sql  # noqa: E402
from turingsql.prompt import build_messages  # noqa: E402
from turingsql.schema import serialize_schema  # noqa: E402

DB = OLIST_DIR / "olist_marts.db"
Pair = tuple[str, str, str, str]  # (level, family, question, sql)

STATES = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "PE", "CE", "ES"]
SMALL_STATES = ["AC", "AP", "RR", "RO", "TO", "SE", "AL", "PI"]
REGIONS = ["Southeast", "South", "Northeast", "Center-West", "North"]
CATS = ["bed_bath_table", "sports_leisure", "furniture_decor", "health_beauty", "housewares", "auto",
        "computers_accessories", "toys", "watches_gifts", "telephony", "baby", "perfumery", "stationery",
        "fashion_bags_accessories", "cool_stuff"]
PAY = ["credit_card", "boleto", "voucher", "debit_card"]
STATUSES = ["canceled", "shipped", "unavailable", "processing", "invoiced"]
SEGMENTS = ["One-time high value - lapsed", "One-time high value - recent", "One-time standard - lapsed",
            "One-time standard - recent", "Repeat - active", "Repeat - lapsed"]
YEARS = [2017, 2018]
MONTHS = [f"{y}-{m:02d}" for y in YEARS for m in range(1, 13) if (y, m) <= (2018, 8)]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"]


def nice(c: str) -> str:
    return c.replace("_", " ")


def month_words(ym: str) -> str:
    y, m = ym.split("-")
    return f"{MONTH_NAMES[int(m) - 1]} {y}"


def pick(rng: random.Random, options: list[str]) -> str:
    return rng.choice(options)


def families(rng: random.Random) -> list[Pair]:
    P: list[Pair] = []

    def add(level: str, fam: str, questions: list[str], sql: str) -> None:
        P.append((level, fam, rng.choice(questions), re.sub(r"\s+", " ", sql).strip()))

    # ---------------- easy: one table, one filter or aggregate ----------------
    for s in STATES + SMALL_STATES:
        add("easy", "orders_in_state",
            [f"How many orders were placed by customers in {s}?", f"Count the orders from the state of {s}.",
             f"How many orders came from {s}?"],
            f"SELECT COUNT(*) FROM fact_orders WHERE customer_state = '{s}'")
        add("easy", "avg_review_state",
            [f"What is the average review score for orders from {s}?", f"Average review score in {s}?"],
            f"SELECT AVG(review_score) FROM fact_orders WHERE customer_state = '{s}'")
        add("easy", "sellers_in_state",
            [f"How many sellers are located in {s}?", f"Count the sellers based in {s}."],
            f"SELECT COUNT(*) FROM dim_seller WHERE state = '{s}'")
    for st in STATUSES:
        add("easy", "orders_status",
            [f"How many orders have the status '{st}'?", f"Count the {st} orders."],
            f"SELECT COUNT(*) FROM fact_orders WHERE order_status = '{st}'")
    for c in CATS:
        add("easy", "products_in_category",
            [f"How many products are in the {nice(c)} category?", f"Count the {nice(c)} products."],
            f"SELECT COUNT(*) FROM dim_product WHERE category = '{c}'")
        add("easy", "heaviest_product",
            [f"What is the weight in grams of the heaviest {nice(c)} product?",
             f"Maximum product weight in the {nice(c)} category?"],
            f"SELECT MAX(weight_g) FROM dim_product WHERE category = '{c}'")
    for p in PAY:
        add("easy", "orders_payment",
            [f"How many orders were paid mainly by {nice(p)}?", f"Count the orders whose main payment type is {nice(p)}."],
            f"SELECT COUNT(*) FROM fact_orders WHERE main_payment_type = '{p}'")
    for y in YEARS:
        add("easy", "delivered_year",
            [f"How many orders purchased in {y} were delivered?", f"Count the delivered orders from {y}."],
            f"SELECT COUNT(*) FROM fact_orders WHERE is_delivered = 1 AND purchase_date BETWEEN '{y}-01-01' AND '{y}-12-31'")
        add("easy", "holidays_year",
            [f"How many public holidays are there in {y} in the date table?", f"Count the holiday dates in {y}."],
            f"SELECT COUNT(*) FROM dim_date WHERE is_holiday = 1 AND year = {y}")
    for r in REGIONS:
        add("easy", "customers_region",
            [f"How many customers live in the {r} region?", f"Count the customers in the {r}."],
            f"SELECT COUNT(*) FROM dim_customer WHERE region = '{r}'")
    for sg in SEGMENTS:
        add("easy", "customers_segment",
            [f"How many customers are in the '{sg}' segment?", f"Count the '{sg}' customers."],
            f"SELECT COUNT(*) FROM rfm_segments WHERE segment = '{sg}'")
    for n in [2, 3, 4, 5]:
        add("easy", "orders_n_items",
            [f"How many orders contain at least {n} items?", f"Count the orders with {n} or more items."],
            f"SELECT COUNT(*) FROM fact_orders WHERE n_items >= {n}")
    for k in [1, 2, 3, 4, 5]:
        add("easy", "review_k",
            [f"How many orders received a review score of {k}?", f"Count the orders rated {k} out of 5."],
            f"SELECT COUNT(*) FROM fact_orders WHERE review_score = {k}")
    for q, col, fn, cond in [
        ("What is the average freight paid per order?", "freight_total", "AVG", ""),
        ("What is the largest total item price on a single order?", "items_price", "MAX", ""),
        ("What is the average promised delivery time in days?", "estimated_days", "AVG", ""),
        ("What is the average number of days a delivered order took to arrive?", "delivery_days", "AVG",
         " WHERE is_delivered = 1"),
        ("What is the highest number of payment installments used on one order?", "max_installments", "MAX", ""),
        ("What is the average total amount paid per order?", "paid_total", "AVG", ""),
        ("What is the longest delivery time in days for a delivered order?", "delivery_days", "MAX",
         " WHERE is_delivered = 1"),
        ("What is the average distance in km between sellers and customers per order?", "avg_distance_km", "AVG", ""),
    ]:
        add("easy", f"agg_{col}_{fn}", [q], f"SELECT {fn}({col}) FROM fact_orders{cond}")
    for x in [100, 200, 500, 1000]:
        add("easy", "orders_over_price",
            [f"How many orders have an item total above {x} reais?", f"Count the orders whose items cost more than {x}."],
            f"SELECT COUNT(*) FROM fact_orders WHERE items_price > {x}")
    for d in [15, 20, 25, 40]:
        add("easy", "slow_orders",
            [f"How many delivered orders took longer than {d} days?", f"Count delivered orders with a delivery time over {d} days."],
            f"SELECT COUNT(*) FROM fact_orders WHERE is_delivered = 1 AND delivery_days > {d}")

    # ---------------- medium: join, group by, order by ----------------
    for n in [3, 5, 8, 10]:
        add("medium", "top_states_delivered",
            [f"Which {n} states have the most delivered orders? Show the state and the count.",
             f"List the top {n} customer states by number of delivered orders."],
            f"SELECT customer_state, COUNT(*) AS n FROM fact_orders WHERE is_delivered = 1 GROUP BY customer_state ORDER BY n DESC LIMIT {n}")
        add("medium", "slowest_states",
            [f"Which {n} states have the longest average delivery time? Show the state and the average days.",
             f"Top {n} states by average delivery days for delivered orders."],
            f"SELECT customer_state, AVG(delivery_days) AS d FROM fact_orders WHERE is_delivered = 1 GROUP BY customer_state ORDER BY d DESC LIMIT {n}")
        add("medium", "top_categories_items",
            [f"Which {n} product categories have the most items sold? Show the category and the count.",
             f"Top {n} categories by number of order items."],
            f"SELECT p.category, COUNT(*) AS n FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id GROUP BY p.category ORDER BY n DESC LIMIT {n}")
        add("medium", "sellers_per_state",
            [f"Which {n} states have the most sellers? Show the state and the number of sellers.",
             f"List the {n} states with the highest seller counts."],
            f"SELECT state, COUNT(*) AS n FROM dim_seller GROUP BY state ORDER BY n DESC LIMIT {n}")
        add("medium", "late_states",
            [f"Which {n} states have the most late deliveries? Show the state and the count.",
             f"Top {n} customer states by number of late orders."],
            f"SELECT customer_state, COUNT(*) AS n FROM fact_orders WHERE is_late = 1 GROUP BY customer_state ORDER BY n DESC LIMIT {n}")
    for s in ["SP", "RJ", "MG", "RS", "PR", "BA"]:
        for n in [5, 10]:
            add("medium", "top_cities_state",
                [f"Which {n} cities in {s} have the most customers? Show the city and the count.",
                 f"List the top {n} cities of {s} by number of customers."],
                f"SELECT city, COUNT(*) AS n FROM dim_customer WHERE state = '{s}' GROUP BY city ORDER BY n DESC LIMIT {n}")
    add("medium", "review_by_region",
        ["What is the average review score for each customer region? Highest first.",
         "Average review score by region, best region first."],
        "SELECT c.region, AVG(o.review_score) AS r FROM fact_orders o JOIN dim_customer c ON c.customer_unique_id = o.customer_unique_id GROUP BY c.region ORDER BY r DESC")
    add("medium", "delivery_by_region",
        ["What is the average delivery time in days for each region, for delivered orders?",
         "Average delivery days by customer region, slowest first."],
        "SELECT c.region, AVG(o.delivery_days) AS d FROM fact_orders o JOIN dim_customer c ON c.customer_unique_id = o.customer_unique_id WHERE o.is_delivered = 1 GROUP BY c.region ORDER BY d DESC")
    add("medium", "orders_by_payment",
        ["How many orders were there for each main payment type? Most common first.",
         "Count orders by main payment type, largest first."],
        "SELECT main_payment_type, COUNT(*) AS n FROM fact_orders GROUP BY main_payment_type ORDER BY n DESC")
    add("medium", "installments_by_payment",
        ["What is the average maximum number of installments for each main payment type?"],
        "SELECT main_payment_type, AVG(max_installments) FROM fact_orders GROUP BY main_payment_type")
    add("medium", "review_dist",
        ["How many orders received each review score? Show the score and the count, by score.",
         "Show the distribution of review scores."],
        "SELECT review_score, COUNT(*) FROM fact_orders WHERE review_score IS NOT NULL GROUP BY review_score ORDER BY review_score")
    add("medium", "review_late_vs_ontime",
        ["What is the average review score for late and on-time delivered orders?",
         "Compare the average review score of late and on-time deliveries."],
        "SELECT is_late, AVG(review_score) FROM fact_orders WHERE is_delivered = 1 GROUP BY is_late")
    add("medium", "orders_by_weekday",
        ["How many orders were placed on each day of the week? Use weekday number 0 to 6.",
         "Count orders by weekday number."],
        "SELECT d.weekday_num, COUNT(*) FROM fact_orders o JOIN dim_date d ON d.date = o.purchase_date GROUP BY d.weekday_num ORDER BY d.weekday_num")
    add("medium", "weekend_orders",
        ["How many orders were placed on weekends and how many on weekdays?"],
        "SELECT d.is_weekend, COUNT(*) FROM fact_orders o JOIN dim_date d ON d.date = o.purchase_date GROUP BY d.is_weekend")
    add("medium", "customers_by_segment",
        ["How many customers are in each segment? Largest first.", "Customer count per RFM segment, biggest first."],
        "SELECT segment, COUNT(*) AS n FROM rfm_segments GROUP BY segment ORDER BY n DESC")
    add("medium", "customers_by_region",
        ["How many customers are in each region? Largest first.", "Customer count per region, biggest first."],
        "SELECT region, COUNT(*) AS n FROM dim_customer GROUP BY region ORDER BY n DESC")
    for y in YEARS:
        add("medium", "orders_per_month",
            [f"How many orders were placed in each month of {y}?", f"Monthly order counts for {y}."],
            f"SELECT strftime('%Y-%m', purchase_date) AS m, COUNT(*) FROM fact_orders WHERE purchase_date BETWEEN '{y}-01-01' AND '{y}-12-31' GROUP BY m ORDER BY m")
    for x in [150, 200, 250, 300]:
        add("medium", "states_price_over",
            [f"Which states have an average order item total above {x} reais? Show the state and the average.",
             f"List the states where the average items price per order exceeds {x}."],
            f"SELECT customer_state, AVG(items_price) AS a FROM fact_orders GROUP BY customer_state HAVING AVG(items_price) > {x} ORDER BY a DESC")
    for c in CATS[:10]:
        add("medium", "avg_price_category",
            [f"What is the average item price in the {nice(c)} category?", f"Average price of {nice(c)} items?"],
            f"SELECT AVG(i.price) FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id WHERE p.category = '{c}'")
    for n in [500, 1000, 2000, 5000]:
        add("medium", "categories_min_items",
            [f"Which product categories have more than {n} items sold? Show the category and the count, largest first."],
            f"SELECT p.category, COUNT(*) AS n FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id GROUP BY p.category HAVING COUNT(*) > {n} ORDER BY n DESC")
    for s in STATES[:8]:
        add("medium", "top_sellers_state",
            [f"Which 5 sellers in {s} sold the most items? Show the seller id and the count.",
             f"Top 5 sellers from {s} by number of items sold."],
            f"SELECT i.seller_id, COUNT(*) AS n FROM fact_order_items i JOIN dim_seller s ON s.seller_id = i.seller_id WHERE s.state = '{s}' GROUP BY i.seller_id ORDER BY n DESC LIMIT 5")
    add("medium", "freight_by_state",
        ["Which 5 states have the highest average freight value per item?", "Top 5 states by average freight per item."],
        "SELECT customer_state, AVG(freight_value) AS f FROM fact_order_items GROUP BY customer_state ORDER BY f DESC LIMIT 5")
    add("medium", "distance_by_state",
        ["Which 5 customer states have the longest average seller distance per order?"],
        "SELECT customer_state, AVG(avg_distance_km) AS d FROM fact_orders GROUP BY customer_state ORDER BY d DESC LIMIT 5")
    add("medium", "holidays_by_year",
        ["How many holidays are there in each year of the date table?"],
        "SELECT year, COUNT(*) FROM dim_date WHERE is_holiday = 1 GROUP BY year ORDER BY year")

    # ---------------- hard: CTE, window, ratios, subqueries ----------------
    for y in YEARS:
        add("hard", "mom_growth",
            [f"For each month of {y}, what was the order count and the change from the previous month?",
             f"Month-over-month change in the number of orders during {y}."],
            f"WITH m AS (SELECT strftime('%Y-%m', purchase_date) AS month, COUNT(*) AS n FROM fact_orders WHERE purchase_date BETWEEN '{y}-01-01' AND '{y}-12-31' GROUP BY month) SELECT month, n, n - LAG(n) OVER (ORDER BY month) AS change FROM m ORDER BY month")
        add("hard", "running_orders",
            [f"Show the cumulative number of orders by month for {y}.", f"Running total of orders per month in {y}."],
            f"WITH m AS (SELECT strftime('%Y-%m', purchase_date) AS month, COUNT(*) AS n FROM fact_orders WHERE purchase_date BETWEEN '{y}-01-01' AND '{y}-12-31' GROUP BY month) SELECT month, SUM(n) OVER (ORDER BY month) FROM m ORDER BY month")
        add("hard", "best_month_year",
            [f"Which month of {y} had the most orders, and how many?", f"Busiest month in {y} by order count."],
            f"SELECT strftime('%Y-%m', purchase_date) AS month, COUNT(*) AS n FROM fact_orders WHERE purchase_date BETWEEN '{y}-01-01' AND '{y}-12-31' GROUP BY month ORDER BY n DESC LIMIT 1")
    add("hard", "payment_share",
        ["What percentage of orders uses each main payment type?", "Share of orders by main payment type, in percent."],
        "SELECT main_payment_type, 100.0 * COUNT(*) / SUM(COUNT(*)) OVER () AS pct FROM fact_orders GROUP BY main_payment_type ORDER BY pct DESC")
    add("hard", "region_share_orders",
        ["What share of all orders comes from each customer region?"],
        "SELECT c.region, 100.0 * COUNT(*) / SUM(COUNT(*)) OVER () FROM fact_orders o JOIN dim_customer c ON c.customer_unique_id = o.customer_unique_id GROUP BY c.region ORDER BY 2 DESC")
    for n in [2, 3, 4]:
        add("hard", "customers_n_delivered",
            [f"How many customers have placed at least {n} delivered orders?", f"Count customers with {n} or more delivered orders."],
            f"SELECT COUNT(*) FROM (SELECT customer_unique_id FROM fact_orders WHERE is_delivered = 1 GROUP BY customer_unique_id HAVING COUNT(*) >= {n})")
    for m in [500, 800, 1000, 2000]:
        add("hard", "late_rate_states_min",
            [f"Among states with at least {m} delivered orders, which has the highest share of late orders?",
             f"Of the states with {m}+ delivered orders, which one is late most often? Show the percentage."],
            f"SELECT customer_state, 100.0 * AVG(is_late) AS pct FROM fact_orders WHERE is_delivered = 1 GROUP BY customer_state HAVING COUNT(*) >= {m} ORDER BY pct DESC LIMIT 1")
    for r in REGIONS:
        add("hard", "top_cat_region",
            [f"Which product category sold the most items in the {r} region?", f"Best-selling category by item count for {r} customers."],
            f"SELECT p.category, COUNT(*) AS n FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id JOIN dim_customer c ON c.customer_unique_id = i.customer_unique_id WHERE c.region = '{r}' GROUP BY p.category ORDER BY n DESC LIMIT 1")
    add("hard", "cat_below_avg_review",
        ["Which product categories have an average order review score below the overall average? Show category and average."],
        "WITH x AS (SELECT p.category, AVG(o.review_score) AS r FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id JOIN fact_orders o ON o.order_id = i.order_id GROUP BY p.category) SELECT category, r FROM x WHERE r < (SELECT AVG(review_score) FROM fact_orders) ORDER BY r")
    for s in STATES[:8]:
        add("hard", "orders_above_state_avg",
            [f"How many orders from {s} have an item total above the average for {s}?",
             f"Count the {s} orders priced above the state average."],
            f"SELECT COUNT(*) FROM fact_orders WHERE customer_state = '{s}' AND items_price > (SELECT AVG(items_price) FROM fact_orders WHERE customer_state = '{s}')")
    add("hard", "state_yoy",
        ["For each state, how many orders were placed in 2017 and in 2018, and what is the difference? Show the 5 largest increases."],
        "WITH s AS (SELECT customer_state, SUM(purchase_date BETWEEN '2017-01-01' AND '2017-12-31') AS y17, SUM(purchase_date BETWEEN '2018-01-01' AND '2018-12-31') AS y18 FROM fact_orders GROUP BY customer_state) SELECT customer_state, y17, y18, y18 - y17 AS diff FROM s ORDER BY diff DESC LIMIT 5")
    add("hard", "moving_avg",
        ["Show the 3-month moving average of monthly order counts."],
        "WITH m AS (SELECT strftime('%Y-%m', purchase_date) AS month, COUNT(*) AS n FROM fact_orders WHERE purchase_date >= '2017-01-01' GROUP BY month) SELECT month, AVG(n) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) FROM m ORDER BY month")
    for n in [3, 5]:
        add("hard", "rank_states_review",
            [f"Rank the {n} states with the best average review score among states with at least 1,000 reviewed orders."],
            f"SELECT customer_state, AVG(review_score) AS r FROM fact_orders WHERE review_score IS NOT NULL GROUP BY customer_state HAVING COUNT(*) >= 1000 ORDER BY r DESC LIMIT {n}")
    for c in CATS[:8]:
        add("hard", "low_review_cat",
            [f"What percentage of orders containing {nice(c)} items got a review of 1 or 2?",
             f"Share of {nice(c)} orders with a poor review (1 or 2 stars)."],
            f"SELECT 100.0 * AVG(o.review_score <= 2) FROM fact_orders o WHERE o.review_score IS NOT NULL AND o.order_id IN (SELECT i.order_id FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id WHERE p.category = '{c}')")
    add("hard", "repeat_by_segment_share",
        ["What percentage of customers falls into each segment?"],
        "SELECT segment, 100.0 * COUNT(*) / SUM(COUNT(*)) OVER () AS pct FROM rfm_segments GROUP BY segment ORDER BY pct DESC")
    for y in YEARS:
        add("hard", "top_seller_year",
            [f"Which seller sold the most items in {y}? Show the seller id and the count."],
            f"SELECT seller_id, COUNT(*) AS n FROM fact_order_items WHERE purchase_date BETWEEN '{y}-01-01' AND '{y}-12-31' GROUP BY seller_id ORDER BY n DESC LIMIT 1")

    # ---------------- definition: needs the business meaning of a metric ----------------
    add("definition", "revenue_total",
        ["What is our total revenue?", "How much revenue have we made?", "Total revenue in the analysis window?"],
        "SELECT SUM(price) FROM fact_order_items WHERE is_revenue_item = 1")
    add("definition", "freight_revenue_total",
        ["What is the total freight revenue?"],
        "SELECT SUM(freight_value) FROM fact_order_items WHERE is_revenue_item = 1")
    add("definition", "aov_total",
        ["What is the average order value?", "What is our AOV?"],
        "SELECT SUM(price) / COUNT(DISTINCT order_id) FROM fact_order_items WHERE is_revenue_item = 1")
    add("definition", "repeat_rate_total",
        ["What is our repeat rate?", "What percentage of customers are repeat customers?"],
        "WITH c AS (SELECT customer_unique_id, COUNT(*) AS n FROM fact_orders WHERE is_revenue_order = 1 GROUP BY customer_unique_id) SELECT 100.0 * SUM(n >= 2) / COUNT(*) FROM c")
    add("definition", "repeat_customers_count",
        ["How many repeat customers do we have?"],
        "SELECT COUNT(*) FROM (SELECT customer_unique_id FROM fact_orders WHERE is_revenue_order = 1 GROUP BY customer_unique_id HAVING COUNT(*) >= 2)")
    add("definition", "late_rate_total",
        ["What is the late delivery rate?", "What percentage of delivered orders arrive late?"],
        "SELECT 100.0 * AVG(is_late) FROM fact_orders WHERE is_revenue_order = 1")
    add("definition", "low_review_share",
        ["What share of reviewed orders has a low review?", "What percentage of orders got a low review score?"],
        "SELECT 100.0 * AVG(review_score <= 2) FROM fact_orders WHERE review_score IS NOT NULL")
    for y in YEARS:
        add("definition", "revenue_year",
            [f"How much revenue did we make in {y}?", f"Revenue for {y}."],
            f"SELECT SUM(price) FROM fact_order_items WHERE is_revenue_item = 1 AND purchase_date BETWEEN '{y}-01-01' AND '{y}-12-31'")
        add("definition", "aov_year",
            [f"What was the average order value in {y}?"],
            f"SELECT SUM(price) / COUNT(DISTINCT order_id) FROM fact_order_items WHERE is_revenue_item = 1 AND purchase_date BETWEEN '{y}-01-01' AND '{y}-12-31'")
        add("definition", "late_rate_year",
            [f"What was the late rate in {y}?"],
            f"SELECT 100.0 * AVG(is_late) FROM fact_orders WHERE is_revenue_order = 1 AND purchase_date BETWEEN '{y}-01-01' AND '{y}-12-31'")
    for s in STATES:
        add("definition", "revenue_state",
            [f"How much revenue came from customers in {s}?", f"What is the revenue for {s}?"],
            f"SELECT SUM(price) FROM fact_order_items WHERE is_revenue_item = 1 AND customer_state = '{s}'")
        add("definition", "aov_state",
            [f"What is the average order value in {s}?"],
            f"SELECT SUM(price) / COUNT(DISTINCT order_id) FROM fact_order_items WHERE is_revenue_item = 1 AND customer_state = '{s}'")
        add("definition", "late_rate_state",
            [f"What is the late rate for {s}?", f"What percentage of {s} deliveries were late?"],
            f"SELECT 100.0 * AVG(is_late) FROM fact_orders WHERE is_revenue_order = 1 AND customer_state = '{s}'")
    for c in CATS:
        add("definition", "revenue_category",
            [f"How much revenue did the {nice(c)} category bring in?", f"Revenue from {nice(c)}."],
            f"SELECT SUM(i.price) FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id WHERE i.is_revenue_item = 1 AND p.category = '{c}'")
    for r in REGIONS:
        add("definition", "revenue_region",
            [f"What was the revenue in the {r} region?"],
            f"SELECT SUM(i.price) FROM fact_order_items i JOIN dim_customer c ON c.customer_unique_id = i.customer_unique_id WHERE i.is_revenue_item = 1 AND c.region = '{r}'")
        add("definition", "late_rate_region",
            [f"What is the late rate for the {r} region?"],
            f"SELECT 100.0 * AVG(o.is_late) FROM fact_orders o JOIN dim_customer c ON c.customer_unique_id = o.customer_unique_id WHERE o.is_revenue_order = 1 AND c.region = '{r}'")
    for ym in MONTHS[::2]:
        add("definition", "active_customers_month",
            [f"How many active customers did we have in {month_words(ym)}?", f"Active customers in {ym}?"],
            f"SELECT COUNT(DISTINCT customer_unique_id) FROM fact_orders WHERE is_revenue_order = 1 AND strftime('%Y-%m', purchase_date) = '{ym}'")
    for ym in MONTHS[1::3]:
        add("definition", "revenue_month",
            [f"What was the revenue in {month_words(ym)}?", f"Revenue for {ym}."],
            f"SELECT SUM(price) FROM fact_order_items WHERE is_revenue_item = 1 AND strftime('%Y-%m', purchase_date) = '{ym}'")
    for n in [3, 5, 10]:
        add("definition", "top_states_revenue",
            [f"Which {n} states have the highest revenue?", f"Top {n} states by revenue."],
            f"SELECT customer_state, SUM(price) AS rev FROM fact_order_items WHERE is_revenue_item = 1 GROUP BY customer_state ORDER BY rev DESC LIMIT {n}")
        add("definition", "top_categories_revenue",
            [f"Which {n} product categories earn the most revenue?"],
            f"SELECT p.category, SUM(i.price) AS rev FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id WHERE i.is_revenue_item = 1 GROUP BY p.category ORDER BY rev DESC LIMIT {n}")
        add("definition", "revenue_per_resident",
            [f"Which {n} states have the highest revenue per 1,000 residents?"],
            f"WITH r AS (SELECT customer_state, SUM(price) AS rev FROM fact_order_items WHERE is_revenue_item = 1 GROUP BY customer_state), p AS (SELECT state, MAX(state_population) AS pop FROM dim_customer GROUP BY state) SELECT r.customer_state, 1000.0 * r.rev / p.pop AS per_k FROM r JOIN p ON p.state = r.customer_state ORDER BY per_k DESC LIMIT {n}")
    add("definition", "monthly_revenue",
        ["Show revenue by month.", "What is the monthly revenue?"],
        "SELECT strftime('%Y-%m', purchase_date) AS month, SUM(price) FROM fact_order_items WHERE is_revenue_item = 1 GROUP BY month ORDER BY month")
    # ---------------- more hard and medium families ----------------
    for c in CATS[:8]:
        add("hard", "top_seller_category",
            [f"Which seller sold the most {nice(c)} items? Show the seller id and the count.",
             f"Top seller of {nice(c)} by number of items."],
            f"SELECT i.seller_id, COUNT(*) AS n FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id WHERE p.category = '{c}' GROUP BY i.seller_id ORDER BY n DESC LIMIT 1")
    for c in CATS[:10]:
        add("hard", "category_item_share",
            [f"What percentage of all items sold belongs to the {nice(c)} category?",
             f"Share of items sold that are {nice(c)}, in percent."],
            f"SELECT 100.0 * AVG(p.category = '{c}') FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id")
    for d in [60, 90, 120]:
        add("hard", "second_order_within",
            [f"How many customers placed their second delivered order within {d} days of their first?",
             f"Count customers whose second delivered order came {d} days or less after the first."],
            f"WITH o AS (SELECT customer_unique_id, order_purchase_timestamp AS t, ROW_NUMBER() OVER (PARTITION BY customer_unique_id ORDER BY order_purchase_timestamp) AS n FROM fact_orders WHERE is_delivered = 1) SELECT COUNT(*) FROM o a JOIN o b ON b.customer_unique_id = a.customer_unique_id AND a.n = 1 AND b.n = 2 WHERE julianday(b.t) - julianday(a.t) <= {d}")
    for n in [5, 8, 12]:
        add("hard", "rank_states_orders",
            [f"Rank the top {n} states by number of orders and show each state's rank.",
             f"Give the {n} states with the most orders along with their rank."],
            f"SELECT customer_state, COUNT(*) AS n, RANK() OVER (ORDER BY COUNT(*) DESC) AS rnk FROM fact_orders GROUP BY customer_state ORDER BY rnk LIMIT {n}")
    for s in STATES[:8]:
        add("hard", "best_month_state",
            [f"Which month had the most orders from {s}, and how many?", f"Busiest month for {s} by order count."],
            f"SELECT strftime('%Y-%m', purchase_date) AS month, COUNT(*) AS n FROM fact_orders WHERE customer_state = '{s}' GROUP BY month ORDER BY n DESC LIMIT 1")
    for k in [2, 3, 4, 5]:
        add("hard", "late_rate_big_orders",
            [f"Among delivered orders with at least {k} items, what percentage arrived late?",
             f"Late percentage for delivered orders that contain {k} or more items."],
            f"SELECT 100.0 * AVG(is_late) FROM fact_orders WHERE is_delivered = 1 AND n_items >= {k}")
    for s in STATES[:6]:
        add("medium", "orders_per_month_state",
            [f"How many orders did {s} place in each month of 2017?", f"Monthly order counts for {s} in 2017."],
            f"SELECT strftime('%Y-%m', purchase_date) AS m, COUNT(*) FROM fact_orders WHERE customer_state = '{s}' AND purchase_date BETWEEN '2017-01-01' AND '2017-12-31' GROUP BY m ORDER BY m")
        add("medium", "payment_state",
            [f"How many orders in {s} used each main payment type?", f"Orders by main payment type for {s}."],
            f"SELECT main_payment_type, COUNT(*) FROM fact_orders WHERE customer_state = '{s}' GROUP BY main_payment_type ORDER BY 2 DESC")
    for n in [3, 5, 10]:
        add("medium", "best_review_categories",
            [f"Which {n} categories have the best average review score among those with at least 500 items sold?",
             f"Top {n} categories by average review score (minimum 500 items)."],
            f"SELECT p.category, AVG(o.review_score) AS r FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id JOIN fact_orders o ON o.order_id = i.order_id GROUP BY p.category HAVING COUNT(*) >= 500 ORDER BY r DESC LIMIT {n}")
        add("medium", "price_by_state",
            [f"Which {n} states have the highest average item price?", f"Top {n} states by average price per item."],
            f"SELECT customer_state, AVG(price) AS p FROM fact_order_items GROUP BY customer_state ORDER BY p DESC LIMIT {n}")
    for n in [50, 100, 200, 500]:
        add("medium", "sellers_many_items",
            [f"How many sellers have sold more than {n} items?", f"Count the sellers with over {n} items sold."],
            f"SELECT COUNT(*) FROM (SELECT seller_id FROM fact_order_items GROUP BY seller_id HAVING COUNT(*) > {n})")
    add("medium", "late_by_region",
        ["How many late orders are there in each region? Most first."],
        "SELECT c.region, COUNT(*) AS n FROM fact_orders o JOIN dim_customer c ON c.customer_unique_id = o.customer_unique_id WHERE o.is_late = 1 GROUP BY c.region ORDER BY n DESC")

    add("definition", "late_share_revenue_state",
        ["Which 5 states have the highest late rate among states with at least 1,000 delivered orders?"],
        "SELECT customer_state, 100.0 * AVG(is_late) AS pct FROM fact_orders WHERE is_revenue_order = 1 GROUP BY customer_state HAVING COUNT(*) >= 1000 ORDER BY pct DESC LIMIT 5")
    return P


def norm_sql(s: str) -> str:
    return re.sub(r"[\s;]+", " ", s.lower()).strip()


def tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=OLIST_DIR / "olist_train_pairs.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    pool = families(rng)
    seen: set[str] = set()
    ok: list[Pair] = []
    stats = {"generated": len(pool), "duplicate": 0, "sql_failed": 0, "empty_result": 0, "overlap_eval": 0}

    # dev and the frozen test set: used only to drop overlapping pairs (counts printed, no question text)
    held = load_questions("dev")
    try:
        held += load_questions("test")
    except FileNotFoundError:
        pass
    held_sql = {norm_sql(q["gold_sql"]) for q in held}
    held_tok = [tokens(q["question"]) for q in held]

    for level, fam, q, sql in pool:
        key = norm_sql(sql) + "|" + q.lower()
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        res = run_sql(DB, sql, timeout_s=30)
        if res.rows is None:
            stats["sql_failed"] += 1
            print(f"  FAILED [{fam}]: {res.error}: {res.message[:100]}")
            continue
        if not res.rows or all(v is None for r in res.rows for v in r):
            stats["empty_result"] += 1
            continue
        t = tokens(q)
        if norm_sql(sql) in held_sql or any(len(t & h) / max(1, len(t | h)) >= 0.8 for h in held_tok):
            stats["overlap_eval"] += 1
            continue
        ok.append((level, fam, q, sql))

    # balanced pick across levels, then shuffle
    quota = {"easy": 0.22, "medium": 0.30, "hard": 0.23, "definition": 0.25}
    chosen: list[Pair] = []
    for level, share in quota.items():
        cands = [p for p in ok if p[0] == level]
        rng.shuffle(cands)
        chosen += cands[: round(args.target * share)]
    rng.shuffle(chosen)

    schema = serialize_schema(DB, n_sample_rows=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    val_path = args.out.with_name("olist_val_pairs.jsonl")
    n_val = 0
    with args.out.open("w", encoding="utf-8") as f, val_path.open("w", encoding="utf-8") as fv:
        for i, (level, fam, q, sql) in enumerate(chosen):
            rec = {"id": f"OLP{i:03d}", "db_id": "olist:marts", "source": "olist-synth", "level": level,
                   "family": fam, "messages": build_messages(schema, q, sql=sql)}
            # every 10th pair (offset 5) is held out for validation loss; every 10th (offset 0) is spot-checked
            if i % 10 == 5:
                fv.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_val += 1
            else:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    review = args.out.with_name("olist_train_pairs_review.md")
    lines = ["# Spot-check (every 10th pair). Is the SQL a correct answer to the question?\n"]
    for i, (level, fam, q, sql) in enumerate(chosen):
        if i % 10 == 0:
            lines.append(f"**OLP{i:03d}** ({level}, {fam})\n- Q: {q}\n- SQL: `{sql}`\n")
    review.write_text("\n".join(lines), encoding="utf-8")

    by_level = {lv: sum(1 for p in chosen if p[0] == lv) for lv in quota}
    print(json.dumps({**stats, "usable": len(ok), "written": len(chosen), "train": len(chosen) - n_val, "val": n_val, "by_level": by_level,
                      "families": len({p[1] for p in chosen})}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
