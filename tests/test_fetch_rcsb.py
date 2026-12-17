## Test RCSB downloads and trimming to the annotated receptor and peptide chains.

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts"))

from fetch_propedia import _trim_to_chains  # noqa: E402


def _atom(serial, name, resname, chain, resseq):
    return (f"ATOM  {serial:>5} {name:<4}{resname:>4} {chain}{resseq:>4}"
            f"    {1.0:8.3f}{2.0:8.3f}{3.0:8.3f}{1.0:6.2f}{20.0:6.2f}"
            f"          {name[0]:>2}\n")


def _entry():
    ## Two copies of the same complex: receptor A/C, peptide B/D.
    lines = [
        "HEADER    HYDROLASE/PEPTIDE                       01-JAN-00   1ABC\n",
        "TITLE     A TEST ENTRY\n",
        "EXPDTA    X-RAY DIFFRACTION\n",
        "REMARK   2 RESOLUTION.    1.80 ANGSTROMS.\n",
        "CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1\n",
        "SEQRES   1 A    2  GLY ALA\n",
    ]
    serial = 1
    for chain in "ABCD":
        for res in (1, 2):
            for name in ("N", "CA", "C", "O"):
                lines.append(_atom(serial, name, "ALA", chain, res))
                serial += 1
        lines.append(f"TER   {serial:>5}      ALA {chain}   2\n")
        serial += 1
    lines.append("END\n")
    return "".join(lines)


def _chains(text, prefixes=("ATOM  ", "HETATM")):
    return sorted({l[21] for l in text.splitlines()
                   if l.startswith(prefixes)})


def test_keeps_only_the_named_chains():
    out = _trim_to_chains(_entry(), ("B", "A"))
    assert _chains(out) == ["A", "B"]


def test_drops_the_second_copy_of_the_complex():
    out = _trim_to_chains(_entry(), ("B", "A"))
    assert "C" not in _chains(out) and "D" not in _chains(out)
    assert sum(1 for l in out.splitlines() if l.startswith("ATOM  ")) == 16


def test_keeps_headers_the_parser_reads():
    out = _trim_to_chains(_entry(), ("B", "A"))
    assert "EXPDTA    X-RAY DIFFRACTION" in out
    assert "RESOLUTION.    1.80" in out
    assert out.startswith("HEADER")


def test_keeps_ter_for_kept_chains_only():
    out = _trim_to_chains(_entry(), ("B", "A"))
    ter = [l for l in out.splitlines() if l.startswith("TER   ")]
    assert sorted(l[21] for l in ter) == ["A", "B"]


def test_absent_chains_give_an_empty_string():
    ## Missing chains should be recorded as chains_absent, not a download error.
    assert _trim_to_chains(_entry(), ("Y", "Z")) == ""


def test_result_is_terminated():
    assert _trim_to_chains(_entry(), ("B", "A")).rstrip().endswith("END")


## Test against a local HTTP server; behavior of the live RCSB host is not tested here.

import http.server
import json
import threading

import fetch_propedia  # noqa: E402


class _Handler(http.server.BaseHTTPRequestHandler):
    entries = {}
    status = {}

    def do_GET(self):  # noqa: N802
        pdb_id = self.path.rsplit("/", 1)[-1].replace(".pdb", "")
        code = self.status.get(pdb_id, 200)
        if code != 200 or pdb_id not in self.entries:
            self.send_error(code if code != 200 else 404)
            return
        body = self.entries[pdb_id].encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class _Server:
    def __init__(self, entries, status=None):
        _Handler.entries = entries
        _Handler.status = status or {}
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.httpd.server_address[1]
        self.t = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.t.start()
        self._saved = fetch_propedia.RCSB_PDB_URL
        fetch_propedia.RCSB_PDB_URL = (
            f"http://127.0.0.1:{self.port}/download/{{pdb_id}}.pdb")
        os.environ["no_proxy"] = "127.0.0.1,localhost"
        os.environ["NO_PROXY"] = "127.0.0.1,localhost"
        return self

    def __exit__(self, *a):
        fetch_propedia.RCSB_PDB_URL = self._saved
        self.httpd.shutdown()


def _manifest(tmp_path, rows):
    p = tmp_path / "man.tsv"
    with open(p, "w") as fh:
        fh.write("#complex_id\tpdb_id\tpeptide_chain\treceptor_chain"
                 "\tpeptide_len\treceptor_len\tresolution\tmethod\n")
        for cid, pdb, pep, rec in rows:
            fh.write(f"{cid}\t{pdb}\t{pep}\t{rec}\t8\t200\t2.0\tXRAY\n")
    return str(p)


def test_route_writes_trimmed_files_where_locate_looks(tmp_path):
    man = _manifest(tmp_path, [("1ABC-B-A", "1ABC", "B", "A")])
    out = str(tmp_path / "structures")
    with _Server({"1ABC": _entry()}):
        rc = fetch_propedia.route_rcsb(man, out, workers=2, limit=0,
                                       cache=str(tmp_path / "cache"))
    assert rc == 0
    ## propedia.locate() looks for <root>/<first char>/<complex_id>.pdb
    written = os.path.join(out, "1", "1ABC-B-A.pdb")
    assert os.path.exists(written)
    assert _chains(open(written).read()) == ["A", "B"]


def test_whole_entries_are_deleted_once_nothing_needs_them(tmp_path):
    man = _manifest(tmp_path, [("1ABC-B-A", "1ABC", "B", "A"),
                               ("1ABC-D-C", "1ABC", "D", "C")])
    out = str(tmp_path / "structures")
    cache = str(tmp_path / "cache")
    with _Server({"1ABC": _entry()}):
        fetch_propedia.route_rcsb(man, out, workers=1, limit=0, cache=cache)
    ## both complexes came out of the one entry, and the entry is gone
    assert os.path.exists(os.path.join(out, "1", "1ABC-B-A.pdb"))
    assert os.path.exists(os.path.join(out, "1", "1ABC-D-C.pdb"))
    assert os.listdir(cache) == []


def test_rerunning_skips_what_is_already_written(tmp_path):
    man = _manifest(tmp_path, [("1ABC-B-A", "1ABC", "B", "A")])
    out = str(tmp_path / "structures")
    with _Server({"1ABC": _entry()}):
        fetch_propedia.route_rcsb(man, out, 1, 0, str(tmp_path / "c1"))
    ## second run with the server returning 500 for everything: still fine,
    ## because nothing is requested
    with _Server({}, status={"1ABC": 500}):
        rc = fetch_propedia.route_rcsb(man, out, 1, 0, str(tmp_path / "c2"))
    assert rc == 0


def test_a_wall_of_identical_failures_aborts_early(tmp_path):
    rows = [(f"1AB{i:03d}-B-A", f"1AB{i:03d}", "B", "A") for i in range(200)]
    man = _manifest(tmp_path, rows)
    status = {pdb: 500 for _, pdb, _, _ in rows}
    with _Server({}, status=status):
        try:
            ## retries=1: the point here is the abort, not the backoff
            fetch_propedia.route_rcsb(man, str(tmp_path / "s"), 4, 0,
                                      str(tmp_path / "c"), retries=1)
        except fetch_propedia.AllFailing as e:
            assert "all failed" in str(e)
        else:
            raise AssertionError("should have aborted")


def test_chains_the_entry_does_not_have_are_recorded_not_written(tmp_path):
    man = _manifest(tmp_path, [("1ABC-Y-Z", "1ABC", "Y", "Z")])
    out = str(tmp_path / "structures")
    with _Server({"1ABC": _entry()}):
        rc = fetch_propedia.route_rcsb(man, out, 1, 0, str(tmp_path / "c"))
    assert rc == 1
    assert not os.path.exists(os.path.join(out, "1", "1ABC-Y-Z.pdb"))
    failed = open(os.path.join(out, "failed.txt")).read()
    assert "chains_absent" in failed


def test_end_is_never_concatenated_onto_an_unterminated_record(tmp_path):
    ## Regression test for a truncated coordinate record.
    truncated = _entry().rstrip("\n")
    assert not truncated.endswith("\n")
    out = _trim_to_chains(truncated, ("B", "A"))
    for line in out.splitlines():
        assert not line.endswith("END") or line == "END"


def test_a_truncated_transfer_is_not_accepted(tmp_path):
    body = _entry()

    class _Short(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            raw = body.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw[:len(raw) // 2])   ## cut off halfway

        def log_message(self, *a):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Short)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    try:
        dest = str(tmp_path / "e.pdb")
        status = fetch_propedia.fetch_one(
            f"http://127.0.0.1:{httpd.server_address[1]}/x.pdb", dest,
            retries=1)
        assert status.startswith("fail"), status
        assert not os.path.exists(dest)
    finally:
        httpd.shutdown()
