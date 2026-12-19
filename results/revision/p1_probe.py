import sys
sys.path.insert(0, "/home/yqc/github/QEC")
import qcloud_vscr_new as q

token = open("/home/yqc/github/QEC/.originq_token").read().strip()
svc = q._make_qcloud_service(token)
print("service ok:", type(svc).__name__)
print("service methods:", [m for m in dir(svc) if not m.startswith("_")])
try:
    be = svc.backend("WK_C180_2")
    print("backend ok:", type(be).__name__)
    print("backend methods:", [m for m in dir(be) if not m.startswith("_")])
    for attr in ("status", "chip_status", "available", "is_available"):
        if hasattr(be, attr):
            try:
                v = getattr(be, attr)
                print(attr, "=", v() if callable(v) else v)
            except Exception as e:
                print(attr, "error:", e)
except Exception as e:
    print("backend error:", repr(e))
# quota / user info if the service exposes it
for attr in ("quota", "user_info", "get_user_info", "remaining_shots", "account"):
    if hasattr(svc, attr):
        try:
            v = getattr(svc, attr)
            print(attr, "=", v() if callable(v) else v)
        except Exception as e:
            print(attr, "error:", repr(e))
print("PROBE_DONE")
