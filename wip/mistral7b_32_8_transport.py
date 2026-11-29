"""Per split at one pair: the transport end-of-run summaries (T23 D2H flush block, T25 handshake wait,
T26 ACK wait) per rank, from every Run B export; mean ms per send / recv (median over runs)."""
import glob, os, re, statistics as st, sys
L = os.path.expanduser("~/Desktop/AP/logs/")
pair_tag, want = sys.argv[1], [tuple(int(x) for x in s.split(",")) for s in sys.argv[2:]]
rx = re.compile(r"\[(T2[2356])\]\[rank(\d)\] (.*)")
out = {}
for e in ("mig5_p3_runB_step1", "mig5_p3_runB_step2", "mig5_p3_runB_step3"):
    for line in open(L + e + "/investigation_runs.txt"):
        if pair_tag not in line or line.startswith("#"):
            continue
        d = line.split()[1]
        for f in glob.glob(f"{L}{e}/{d}/gpu0/*/logs/transport_*.log"):
            cur = {}
            for ln in open(f):
                m = rx.search(ln)
                if not m:
                    continue
                tag, r, rest = m.group(1), int(m.group(2)), m.group(3)
                if tag == "T22":
                    cur[r] = tuple(int(x) for x in re.search(r"split=\[([^\]]+)\]", rest).group(1).split(","))
                    continue
                v = re.search(r"mean=([\d.]+)ms", rest)
                if v and r in cur:
                    out.setdefault(cur[r], {}).setdefault((tag, r), []).append(float(v.group(1)))
print(f"{pair_tag}: mean ms per send/recv, median over runs   T23 D2H flush block | T25 handshake wait (upstream slower) | T26 ACK wait")
for s in want:
    d = out.get(s, {})
    f = lambda tag: " ".join(f"{st.median(d[(tag, r)]):6.2f}" if (tag, r) in d else "     -" for r in range(4))
    print(f"  {str(list(s)):15} T23 {f('T23')} | T25 {f('T25')} | T26 {f('T26')}")
