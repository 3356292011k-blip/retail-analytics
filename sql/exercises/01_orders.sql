-- 第一次练习：一行是一张购买订单。
-- 先执行下面的查询，再尝试依次完成：
-- 1. 改成仅显示 invoice_no、invoice_date、order_amount_gbp 三列。
-- 2. 按 order_amount_gbp 从大到小排序。
-- 3. 筛选 2011 年 11 月（month = '2011-11'）。
-- 4. 不看参考 SQL，计算 2011 年 11 月购买订单数与平均订单金额。
SELECT *
FROM orders
ORDER BY invoice_date, invoice_no
LIMIT 10;
