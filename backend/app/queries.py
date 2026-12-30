"""Queries on the local, generated catalogue."""

ATTRIBUTION = "select conf_id,sku,name,brand,main_category,type,color,collection,model,fit,audience,ground,purpose,first_day_on_sale,last_day_on_sale from products where sku = :sku collate nocase"
PRODUCT_CARD = "select * from products where conf_id=:conf_id"
EANS = "select * from variants where conf_id=:conf_id"
RETAIL_SHOPS_WAREHOUSES = "select * from stores"
PURCHASE_LINES_INBOUND = (
    "select * from orders where conf_id=:conf_id and channel='online'"
)
RETAIL_PURCHASE_LINES_INBOUND = (
    "select * from orders where conf_id=:conf_id and channel='retail'"
)
SALES = """select * from sales where conf_id=:conf_id and d between :d_from and :d_to
 and channel='{}' order by d"""
SALES_DAILY_ONLINE = SALES.format("online")
SALES_DAILY_RETAIL = SALES.format("retail")
SALES_DAILY_OFFLINE = SALES.format("offline")
STOCK = """select * from stock where simple_id in ({simple_ids})
 and d between :d_from and :d_to and channel="""
STOCK_DAILY_ONLINE = STOCK + "'online' order by d"
STOCK_DAILY_RETAIL = STOCK + "'retail' order by d"
