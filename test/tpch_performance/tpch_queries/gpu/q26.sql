call gpu_execution('select distinct
    o_custkey
from
    orders
where
    o_orderstatus = ''O''
order by
    o_custkey');
