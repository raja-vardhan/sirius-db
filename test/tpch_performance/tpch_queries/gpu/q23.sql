call gpu_execution('select distinct
    l_shipmode,
    l_returnflag,
    l_linestatus
from
    lineitem
order by
    l_shipmode,
    l_returnflag,
    l_linestatus');
