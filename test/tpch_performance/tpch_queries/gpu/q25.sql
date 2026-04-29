call gpu_execution('select distinct
    l_orderkey,
    l_linenumber
from
    lineitem
order by
    l_orderkey,
    l_linenumber');
