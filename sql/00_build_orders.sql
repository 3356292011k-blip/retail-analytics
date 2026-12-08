-- 将购买明细聚合成订单。取消记录另行统计，不扣回无法匹配的原订单。
DROP TABLE IF EXISTS orders;
CREATE TABLE orders AS
SELECT invoice_no,
       MIN(invoice_date) AS invoice_date,
       MIN(month) AS month,
       MAX(customer_id) AS customer_id,
       MAX(country) AS country,
       COUNT(*) AS line_count,
       SUM(quantity) AS units,
       SUM(amount_gbp) AS order_amount_gbp
FROM line_items
WHERE line_type = 'purchase'
GROUP BY invoice_no;

CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_lines_month ON line_items(month);
