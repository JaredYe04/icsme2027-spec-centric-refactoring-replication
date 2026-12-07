import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import audit, gate, replay

def check(got, expect, label):
    if got != expect:
        raise SystemExit(label + ': ' + repr(got))

check(gate.send("parse_accept_header"), "Accept.from_header", 's0')
check(audit.audit("parse_accept_header"), "Accept.from_header", 'a0')
check(replay.replay("parse_accept_header"), "Accept.from_header", 'r0')
check(gate.send("parse_cache_control_header"), "CacheControl.from_header", 's1')
check(audit.audit("parse_cache_control_header"), "CacheControl.from_header", 'a1')
check(replay.replay("parse_cache_control_header"), "CacheControl.from_header", 'r1')
check(gate.send("parse_content_range_header"), "ContentRange.from_header", 's2')
check(audit.audit("parse_content_range_header"), "ContentRange.from_header", 'a2')
check(replay.replay("parse_content_range_header"), "ContentRange.from_header", 'r2')
check(gate.send("parse_csp_header"), "ContentSecurityPolicy.from_header", 's3')
check(audit.audit("parse_csp_header"), "ContentSecurityPolicy.from_header", 'a3')
check(replay.replay("parse_csp_header"), "ContentSecurityPolicy.from_header", 'r3')
check(gate.send("parse_etags"), "ETagSet.from_header", 's4')
check(audit.audit("parse_etags"), "ETagSet.from_header", 'a4')
check(replay.replay("parse_etags"), "ETagSet.from_header", 'r4')
check(gate.send("parse_if_range_header"), "IfRange.from_header", 's5')
check(audit.audit("parse_if_range_header"), "IfRange.from_header", 'a5')
check(replay.replay("parse_if_range_header"), "IfRange.from_header", 'r5')
check(gate.send("parse_range_header"), "Range.from_header", 's6')
check(audit.audit("parse_range_header"), "Range.from_header", 'a6')
check(replay.replay("parse_range_header"), "Range.from_header", 'r6')
print('ok')
