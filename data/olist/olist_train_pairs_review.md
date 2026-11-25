# Spot-check (every 10th pair). Is the SQL a correct answer to the question?

**OLP000** (definition, aov_state)
- Q: What is the average order value in SP?
- SQL: `SELECT SUM(price) / COUNT(DISTINCT order_id) FROM fact_order_items WHERE is_revenue_item = 1 AND customer_state = 'SP'`

**OLP010** (medium, orders_per_month_state)
- Q: How many orders did PR place in each month of 2017?
- SQL: `SELECT strftime('%Y-%m', purchase_date) AS m, COUNT(*) FROM fact_orders WHERE customer_state = 'PR' AND purchase_date BETWEEN '2017-01-01' AND '2017-12-31' GROUP BY m ORDER BY m`

**OLP020** (medium, payment_state)
- Q: Orders by main payment type for SP.
- SQL: `SELECT main_payment_type, COUNT(*) FROM fact_orders WHERE customer_state = 'SP' GROUP BY main_payment_type ORDER BY 2 DESC`

**OLP030** (easy, orders_in_state)
- Q: Count the orders from the state of AL.
- SQL: `SELECT COUNT(*) FROM fact_orders WHERE customer_state = 'AL'`

**OLP040** (definition, late_rate_state)
- Q: What is the late rate for BA?
- SQL: `SELECT 100.0 * AVG(is_late) FROM fact_orders WHERE is_revenue_order = 1 AND customer_state = 'BA'`

**OLP050** (hard, best_month_state)
- Q: Which month had the most orders from MG, and how many?
- SQL: `SELECT strftime('%Y-%m', purchase_date) AS month, COUNT(*) AS n FROM fact_orders WHERE customer_state = 'MG' GROUP BY month ORDER BY n DESC LIMIT 1`

**OLP060** (medium, slowest_states)
- Q: Which 3 states have the longest average delivery time? Show the state and the average days.
- SQL: `SELECT customer_state, AVG(delivery_days) AS d FROM fact_orders WHERE is_delivered = 1 GROUP BY customer_state ORDER BY d DESC LIMIT 3`

**OLP070** (medium, payment_state)
- Q: How many orders in RS used each main payment type?
- SQL: `SELECT main_payment_type, COUNT(*) FROM fact_orders WHERE customer_state = 'RS' GROUP BY main_payment_type ORDER BY 2 DESC`

**OLP080** (definition, top_categories_revenue)
- Q: Which 5 product categories earn the most revenue?
- SQL: `SELECT p.category, SUM(i.price) AS rev FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id WHERE i.is_revenue_item = 1 GROUP BY p.category ORDER BY rev DESC LIMIT 5`

**OLP090** (definition, aov_year)
- Q: What was the average order value in 2017?
- SQL: `SELECT SUM(price) / COUNT(DISTINCT order_id) FROM fact_order_items WHERE is_revenue_item = 1 AND purchase_date BETWEEN '2017-01-01' AND '2017-12-31'`

**OLP100** (easy, heaviest_product)
- Q: Maximum product weight in the auto category?
- SQL: `SELECT MAX(weight_g) FROM dim_product WHERE category = 'auto'`

**OLP110** (medium, review_by_region)
- Q: Average review score by region, best region first.
- SQL: `SELECT c.region, AVG(o.review_score) AS r FROM fact_orders o JOIN dim_customer c ON c.customer_unique_id = o.customer_unique_id GROUP BY c.region ORDER BY r DESC`

**OLP120** (easy, agg_delivery_days_AVG)
- Q: What is the average number of days a delivered order took to arrive?
- SQL: `SELECT AVG(delivery_days) FROM fact_orders WHERE is_delivered = 1`

**OLP130** (definition, aov_state)
- Q: What is the average order value in MG?
- SQL: `SELECT SUM(price) / COUNT(DISTINCT order_id) FROM fact_order_items WHERE is_revenue_item = 1 AND customer_state = 'MG'`

**OLP140** (easy, orders_n_items)
- Q: How many orders contain at least 4 items?
- SQL: `SELECT COUNT(*) FROM fact_orders WHERE n_items >= 4`

**OLP150** (hard, category_item_share)
- Q: What percentage of all items sold belongs to the computers accessories category?
- SQL: `SELECT 100.0 * AVG(p.category = 'computers_accessories') FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id`

**OLP160** (medium, top_cities_state)
- Q: List the top 10 cities of SP by number of customers.
- SQL: `SELECT city, COUNT(*) AS n FROM dim_customer WHERE state = 'SP' GROUP BY city ORDER BY n DESC LIMIT 10`

**OLP170** (easy, orders_over_price)
- Q: How many orders have an item total above 1000 reais?
- SQL: `SELECT COUNT(*) FROM fact_orders WHERE items_price > 1000`

**OLP180** (easy, orders_in_state)
- Q: How many orders were placed by customers in AP?
- SQL: `SELECT COUNT(*) FROM fact_orders WHERE customer_state = 'AP'`

**OLP190** (hard, best_month_state)
- Q: Which month had the most orders from RJ, and how many?
- SQL: `SELECT strftime('%Y-%m', purchase_date) AS month, COUNT(*) AS n FROM fact_orders WHERE customer_state = 'RJ' GROUP BY month ORDER BY n DESC LIMIT 1`

**OLP200** (medium, top_sellers_state)
- Q: Which 5 sellers in SC sold the most items? Show the seller id and the count.
- SQL: `SELECT i.seller_id, COUNT(*) AS n FROM fact_order_items i JOIN dim_seller s ON s.seller_id = i.seller_id WHERE s.state = 'SC' GROUP BY i.seller_id ORDER BY n DESC LIMIT 5`

**OLP210** (definition, revenue_month)
- Q: What was the revenue in February 2017?
- SQL: `SELECT SUM(price) FROM fact_order_items WHERE is_revenue_item = 1 AND strftime('%Y-%m', purchase_date) = '2017-02'`

**OLP220** (easy, orders_n_items)
- Q: How many orders contain at least 5 items?
- SQL: `SELECT COUNT(*) FROM fact_orders WHERE n_items >= 5`

**OLP230** (hard, top_seller_category)
- Q: Which seller sold the most toys items? Show the seller id and the count.
- SQL: `SELECT i.seller_id, COUNT(*) AS n FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id WHERE p.category = 'toys' GROUP BY i.seller_id ORDER BY n DESC LIMIT 1`

**OLP240** (easy, heaviest_product)
- Q: Maximum product weight in the fashion bags accessories category?
- SQL: `SELECT MAX(weight_g) FROM dim_product WHERE category = 'fashion_bags_accessories'`

**OLP250** (easy, customers_region)
- Q: How many customers live in the Center-West region?
- SQL: `SELECT COUNT(*) FROM dim_customer WHERE region = 'Center-West'`

**OLP260** (medium, top_sellers_state)
- Q: Top 5 sellers from BA by number of items sold.
- SQL: `SELECT i.seller_id, COUNT(*) AS n FROM fact_order_items i JOIN dim_seller s ON s.seller_id = i.seller_id WHERE s.state = 'BA' GROUP BY i.seller_id ORDER BY n DESC LIMIT 5`

**OLP270** (medium, payment_state)
- Q: Orders by main payment type for SC.
- SQL: `SELECT main_payment_type, COUNT(*) FROM fact_orders WHERE customer_state = 'SC' GROUP BY main_payment_type ORDER BY 2 DESC`

**OLP280** (medium, best_review_categories)
- Q: Which 3 categories have the best average review score among those with at least 500 items sold?
- SQL: `SELECT p.category, AVG(o.review_score) AS r FROM fact_order_items i JOIN dim_product p ON p.product_id = i.product_id JOIN fact_orders o ON o.order_id = i.order_id GROUP BY p.category HAVING COUNT(*) >= 500 ORDER BY r DESC LIMIT 3`

**OLP290** (easy, orders_status)
- Q: Count the processing orders.
- SQL: `SELECT COUNT(*) FROM fact_orders WHERE order_status = 'processing'`
