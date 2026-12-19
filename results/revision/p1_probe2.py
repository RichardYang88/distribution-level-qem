import sys, json
sys.path.insert(0, "/home/yqc/github/QEC")
import qcloud_vscr_new as q

token = open("/home/yqc/github/QEC/.originq_token").read().strip()
svc = q._make_qcloud_service(token)
be = svc.backend("WK_C180_2")
try:
    ci = be.chip_info()
    s = str(ci)
    print("chip_info:", s[:2000])
except Exception as e:
    print("chip_info error:", repr(e))
try:
    bb = be.best_qubit_blocks(5)
    blocks = list(bb.qubit_blocks) if bb.qubit_blocks else []
    print("best 5-qubit blocks:", blocks[:3])
except Exception as e:
    print("blocks error:", repr(e))
print("PROBE2_DONE")
