import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import audit, gate, replay

def check(got, expect, label):
    if got != expect:
        raise SystemExit(label + ': ' + repr(got))

check(gate.send("dump_csp_header"), "ContentSecurityPolicy.to_header", 's0')
check(audit.audit("dump_csp_header"), "ContentSecurityPolicy.to_header", 'a0')
check(replay.replay("dump_csp_header"), "ContentSecurityPolicy.to_header", 'r0')
check(gate.send('__other__'), "unmatched", 's1')
check(audit.audit('__other__'), "unmatched", 'a1')
check(replay.replay('__other__'), "unmatched", 'r1')
print('ok')
