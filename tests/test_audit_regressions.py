"""Regressions from the audits (2026-11-29 and after; Claude reviewer agents): files OpenJPEG 2.5.4 rejects or decodes
differently must be declined by the GPU path (and so give OpenJPEG's own result or DecodeError), never decoded another
way; size limits apply before any table is built; threads and streams do not disturb each other.

Host-only tests run without a GPU; the ones marked GPU need one. Runs as a script (pytest collects it too: `python -m pytest tests`).
Needs libopenjp2 2.5.4 (EJ2K_OPENJPEG) and Pillow.
"""
import base64
import io
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

os.environ.setdefault("EJ2K_NO_MEASURE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import exact_gpu_jpeg2000 as ej2k                                       # noqa: E402
from exact_gpu_jpeg2000 import _decoder, _openjpeg, _selfcheck_data, _route  # noqa: E402
from exact_gpu_jpeg2000._codestream import CodestreamError, Unsupported      # noqa: E402

DECLINE = (Unsupported, CodestreamError, _decoder.GpuDeclined)


def cs0():
    return base64.b64decode(_selfcheck_data.CASES[0][3])      # rgb8, tiles, precincts, all modes, SOP/EPH


def declined(data):
    try:
        _decoder.prepare(data)
    except DECLINE:
        return True
    return False


def opj_rejects(data):
    try:
        _openjpeg.decode(data)
    except _openjpeg.OpenJPEGError:
        return True
    return False


def box(t, body):
    return struct.pack(">I", 8 + len(body)) + t + body


def jp2(order):
    cs = cs0()
    w, h = struct.unpack(">II", cs[8:16])
    parts = {"sig": box(b"jP  ", b"\r\n\x87\n"), "ftyp": box(b"ftyp", b"jp2 \x00\x00\x00\x00jp2 "),
             "jp2h": box(b"jp2h", box(b"ihdr", struct.pack(">IIHBBBB", h, w, 3, 7, 7, 0, 0))
                         + box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16))),
             "free": box(b"free", b"\x00" * 4), "jp2c": box(b"jp2c", cs)}
    return b"".join(parts[k] for k in order)


# ---------------------------------------------------------------- host only

def test_jp2_box_order_follows_openjpeg():
    good = jp2(["sig", "ftyp", "jp2h", "jp2c"])
    assert not declined(good) and not opj_rejects(good)
    for order in (["sig", "jp2h", "ftyp", "jp2c"], ["sig", "free", "ftyp", "jp2h", "jp2c"],
                  ["ftyp", "sig", "jp2h", "jp2c"]):
        data = jp2(order)
        assert opj_rejects(data), order
        assert declined(data), order


def test_tnsot_later_part_declined():
    # one tile in three tile-parts with TNsot 0, 2, 0: OpenJPEG stops after the second part (different samples)
    data = open(os.path.join(HERE, "data", "tnsot_020.j2k"), "rb").read()
    assert declined(data)


def _insert_after_first_sot(data, extra):
    i = data.index(b"\xff\x90")
    psot = struct.unpack(">I", data[i + 6:i + 10])[0]
    out = data[:i + 6] + struct.pack(">I", psot + len(extra)) + data[i + 10:i + 12] + extra + data[i + 12:]
    return out


def test_ff30_marker_in_tile_part_header_declined():
    data = _insert_after_first_sot(cs0(), b"\xff\x30")
    assert opj_rejects(data)
    assert declined(data)


def test_empty_poc_declined():
    cs = cs0()
    i = cs.index(b"\xff\x52")                                  # before the COD: an empty POC segment
    data = cs[:i] + b"\xff\x5f\x00\x02" + cs[i:]
    assert opj_rejects(data)
    assert declined(data)


def test_coordinates_near_2_31_declined():
    cs = bytearray(cs0())
    xsiz, ysiz, x0, y0, tw, th, tx0, ty0 = struct.unpack(">8I", cs[8:40])
    s = 1 << 31
    struct.pack_into(">8I", cs, 8, xsiz + s, ysiz, x0 + s, y0, tw, th, tx0 + s, ty0)
    assert declined(bytes(cs))


def test_damaged_settings_file_is_ignored():
    with tempfile.TemporaryDirectory() as td:
        os.environ["EJ2K_SETTINGS_DIR"] = td
        try:
            for content in ("not json", "[]", json.dumps({"x": {"cpu_below_53": None}})):
                with open(os.path.join(td, "settings.json"), "w") as f:
                    f.write(content)
                _route._state.update(settings=None, loaded=False, source="defaults")
                m, src = _route.models()                  # the damaged entry is ignored: the defaults
                assert m is _route.DEFAULTS, (content, src)
        finally:
            del os.environ["EJ2K_SETTINGS_DIR"]
            _route._state.update(settings=None, loaded=False, source="defaults")


def test_cpu_route_without_a_gpu():
    # every GPU hidden (CUDA_VISIBLE_DEVICES=-1): every call takes the CPU route with OpenJPEG's samples, and CUDA is
    # never started, not even imported. (With NVIDIA's Windows driver 560.94 a CUDA start that failed for want of a
    # device crashed the process a moment later whenever another process held most of the GPU's memory; that was
    # the one exit 1 of this test, 2026-11-29.) A settings file is present, so the routing code's machine key is
    # exercised too.
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "settings.json"), "w") as f:
            json.dump({"some GPU|driver 1|8 cpu threads": {}}, f)
        code = ("import faulthandler; faulthandler.enable(all_threads=True);"
                "import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ['EJ2K_NO_MEASURE'] = '1';"
                f"os.environ['EJ2K_SETTINGS_DIR'] = {td!r};"
                f"sys.path.insert(0, {os.path.join(HERE, '..', 'src')!r});"
                "import base64, numpy as np, exact_gpu_jpeg2000 as e; from exact_gpu_jpeg2000 import _selfcheck_data as s;"
                "d = base64.b64decode(s.CASES[0][3]);"
                "a = e.decode(d); b = e.decode(d, gpu=False); c = e.decode([d, d]); r = e.decode_cpu(d);"
                "rep = e.device_report();"
                "assert a.path == 'cpu' and b.path == 'cpu' and all(x.path == 'cpu' for x in c), (a.reason, b.reason);"
                "assert 'hides every GPU' in a.reason and rep['gpu_path'].startswith('off'), (a.reason, rep['gpu_path']);"
                "assert all(np.array_equal(np.asarray(x), y) for x, y in zip(a.components, r.components));"
                "assert all(isinstance(x, np.ndarray) for x in a.components + b.components);"
                "assert 'cupy' not in sys.modules, 'CUDA must not be started without a visible GPU';"
                "print('ok')")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "ok" in p.stdout, (f"exit code {p.returncode} (0x{p.returncode & 0xffffffff:08x})\n"
                                                    f"stdout:\n{p.stdout[-2000:]}\nstderr:\n{p.stderr[-4000:]}")


def test_reference_is_strict():
    # a code-block stream cut short: OpenJPEG's default strict mode fails, so both routes raise DecodeError
    cs = cs0()
    data = cs[:len(cs) * 2 // 3] + b"\xff\xd9"
    assert opj_rejects(data)
    try:
        ej2k.decode(data)
    except ej2k.DecodeError:
        return
    raise AssertionError("a file OpenJPEG rejects in strict mode must raise DecodeError")


# ---------------------------------------------------------------- GPU

def _pillow(img, **kw):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG2000", no_jp2=True, **kw)
    return buf.getvalue()


def test_mixed_code_block_shapes_in_one_batch():
    # 1024x4 and 4x1024 code-blocks in one Tier-1 launch: the shared-memory kernel must size for the largest
    # block, not for the widest times the tallest (or fall back to the global kernel)
    rng = np.random.default_rng(3)
    img = (np.add.outer(np.arange(96), np.arange(160)) % 256).astype(np.uint8) ^ rng.integers(0, 16, (96, 160),
                                                                                               dtype=np.uint8)
    datas = [_pillow(img, codeblock_size=(1024, 4)), _pillow(img, codeblock_size=(4, 1024)),
             _pillow(img, codeblock_size=(64, 64), irreversible=True)]
    imgs = ej2k.decode_batch(datas)
    for d, im in zip(datas, imgs):
        ref = _openjpeg.decode(d)
        assert im.path == "gpu", im.reason
        for a, b in zip(im.components, ref.comps):
            assert np.array_equal(a.get(), b)
    for route in ("shared", "global"):
        for d in datas:
            g = _decoder.decode_gpu(d, t1_route=route)
            ref = _openjpeg.decode(d)
            assert all(np.array_equal(a.get(), b) for a, b in zip(g.components, ref.comps)), route


# ---------------------------------------------------------------- second audit (2026-12-01)

def _jp2_with_jp2h(sub):
    cs = cs0()
    return (box(b"jP  ", b"\r\n\x87\n") + box(b"ftyp", b"jp2 \x00\x00\x00\x00jp2 ")
            + box(b"jp2h", sub) + box(b"jp2c", cs))


def _ihdr():
    cs = cs0()
    w, h = struct.unpack(">II", cs[8:16])
    return box(b"ihdr", struct.pack(">IIHBBBB", h, w, 3, 7, 7, 0, 0))


def test_jp2h_boxes_openjpeg_rejects_are_not_decoded():
    colr = box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16))
    cases = {
        "bpcc of the wrong length": _ihdr() + box(b"bpcc", bytes([7, 7])) + colr,
        "enumerated colr of 3 bytes": _ihdr() + box(b"colr", bytes([1, 0, 0])),
        "3 stray bytes at the end of jp2h": _ihdr() + colr + b"\x00\x00\x00",
    }
    for name, sub in cases.items():
        data = _jp2_with_jp2h(sub)
        assert opj_rejects(data), name
        assert declined(data), name
    ok = _jp2_with_jp2h(_ihdr() + colr + box(b"colr", bytes([1, 0, 0])))     # a later colr is ignored
    assert not opj_rejects(ok) and not declined(ok)
    # colr rules of opj_jp2_read_colr: an ICC box (METH 2) with an empty profile fails; only METH 1 and 2 count as
    # the first colr, so after a METH 0 or 3 box the next colr is still read (and checked)
    for name, sub in {"ICC colr with an empty profile": _ihdr() + box(b"colr", bytes([2, 0, 0])),
                      "METH 3, then an enumerated colr of 3 bytes": _ihdr() + box(b"colr", bytes([3, 0, 0]))
                      + box(b"colr", bytes([1, 0, 0])),
                      "METH 0, then an empty ICC colr": _ihdr() + box(b"colr", bytes([0, 0, 0]))
                      + box(b"colr", bytes([2, 0, 0]))}.items():
        data = _jp2_with_jp2h(sub)
        assert opj_rejects(data), name
        assert declined(data), name
    for name, sub in {"METH 3, then a good colr": _ihdr() + box(b"colr", bytes([3, 0, 0])) + colr,
                      "a good colr, then an empty ICC colr (ignored)": _ihdr() + colr + box(b"colr", bytes([2, 0, 0]))
                      }.items():
        data = _jp2_with_jp2h(sub)
        assert not opj_rejects(data), name
        assert not declined(data), name


def _with_coc_fewer_levels(cs):
    """cs with a main-header COC giving component 1 one decomposition level less than the COD."""
    i = cs.index(b"\xff\x52")
    lcod = struct.unpack(">H", cs[i + 2:i + 4])[0]
    scod = cs[i + 4]
    nl, xcb, ycb, style, transform = cs[i + 9:i + 14]
    prec = cs[i + 14:i + 2 + lcod] if scod & 1 else b""
    body = bytes([1, scod & 1, nl - 1, xcb, ycb, style, transform]) + (prec[:nl] if scod & 1 else b"")
    coc = b"\xff\x53" + struct.pack(">H", 2 + len(body)) + body
    j = i + 2 + lcod
    return cs[:j] + coc + cs[j:]


def test_mct_with_different_resolution_counts_declined():
    data = _with_coc_fewer_levels(cs0())
    assert opj_rejects(data)
    assert declined(data)


def test_huge_layout_declined_before_building_it():
    import time
    w = h = 16000
    siz = struct.pack(">HHHIIIIIIIIH", 0xFF51, 41, 0, w, h, 0, 0, w, h, 0, 0, 1) + bytes([7, 1, 1])
    cod = struct.pack(">HHBBHBBBBBB", 0xFF52, 12 + 6, 1, 0, 1, 0, 5, 4, 4, 0, 1) + bytes([0x11] * 6)
    qcd = struct.pack(">HHB", 0xFF5C, 3 + 16, 0x40) + bytes(16)
    sot = struct.pack(">HHHIBB", 0xFF90, 10, 0, 0, 0, 1)
    data = b"\xff\x4f" + siz + cod + qcd + sot + b"\xff\x93" + b"\xff\xd9"
    t0 = time.perf_counter()
    try:
        _decoder.prepare(data)
        raise AssertionError("not declined")
    except Unsupported as e:
        assert "packets" in str(e) or "code-blocks" in str(e), e
    assert time.perf_counter() - t0 < 5.0


def _rpcl_many_components(w=2000, h=2000, extra=15, sub=255, levels=5):
    """Component 0 at full size, `extra` components subsampled by `sub`, RPCL with 8 x 8 precincts: few packets but a
    position walk of millions of steps (the code re-audit's case)."""
    nc = 1 + extra
    comps = bytes([7, 1, 1]) + bytes([7, sub, sub]) * extra
    siz = struct.pack(">HHHIIIIIIIIH", 0xFF51, 38 + 3 * nc, 0, w, h, 0, 0, w, h, 0, 0, nc) + comps
    cod = struct.pack(">HHBBHBBBBBB", 0xFF52, 12 + levels + 1, 1, 2, 1, 0, levels, 4, 4, 0, 1) + bytes([0x33] * (levels + 1))
    qcd = struct.pack(">HHB", 0xFF5C, 3 + 3 * levels + 1, 0x40) + bytes(3 * levels + 1)
    body = b"\x00" * 16
    sot = struct.pack(">HHHIBB", 0xFF90, 10, 0, 12 + 2 + len(body), 0, 1)
    return b"\xff\x4f" + siz + cod + qcd + sot + b"\xff\x93" + body + b"\xff\xd9"


def test_long_position_walk_declined_before_walking():
    import time
    from exact_gpu_jpeg2000 import _codestream, _packets
    data = _rpcl_many_components()
    assert _packets.walk_visits(_codestream.parse(data)[1]) > _decoder.POS_WALK_MAX
    t0 = time.perf_counter()
    try:
        _decoder.prepare(data)
        raise AssertionError("not declined")
    except Unsupported as e:
        assert "position-driven" in str(e), e
    assert time.perf_counter() - t0 < 2.0


def test_walk_count_is_what_the_walk_does():
    # walk_visits() must count the visit() calls of packet_order exactly (here on the self-check's RPCL-free files and
    # a small RPCL / PCRL / CPRL file made from them)
    from exact_gpu_jpeg2000 import _codestream, _geometry, _packets
    data = _rpcl_many_components(w=96, h=64, extra=2, sub=3, levels=3)
    cs = _codestream.parse(data)[1]
    g = _geometry.build(cs)
    calls = [0]

    def prof(frame, event, arg):
        if event == "call" and frame.f_code.co_name == "visit":
            calls[0] += 1
    for prog in (2, 3, 4):
        for tc in cs.tiles.values():
            tc.progression = prog
        calls[0] = 0
        sys.setprofile(prof)
        try:
            for t in range(cs.ntiles_x * cs.ntiles_y):
                _packets.packet_order(cs, g, t)
        finally:
            sys.setprofile(None)
        assert calls[0] == _packets.walk_visits(cs), (prog, calls[0], _packets.walk_visits(cs))


def test_cached_decline_is_a_new_exception_each_time():
    # a layout-level decline is cached; raising the cached object again would grow its traceback (and keep every
    # declined file's frames alive)
    data = _rpcl_many_components()
    errs = []
    for _ in range(3):
        try:
            _decoder.prepare(data)
        except Unsupported as e:
            errs.append(e)
    assert len(errs) == 3 and errs[0] is not errs[1] and errs[1] is not errs[2]
    depth = []
    for e in errs:
        n, tb = 0, e.__traceback__
        while tb is not None:
            n, tb = n + 1, tb.tb_next
        depth.append(n)
    assert depth[0] == depth[1] == depth[2], depth


def test_layout_bytes_while_another_thread_adds_tables():
    import threading
    import time
    from exact_gpu_jpeg2000 import _codestream
    lay = _decoder._layout(_codestream.parse(cs0())[1])
    g = lay["g"]
    stop = time.perf_counter() + 1.0
    errors = []

    def add():
        k = 0
        while time.perf_counter() < stop:
            cache = g.__dict__.setdefault("_hostcache", {})
            cache[("test", k)] = np.zeros(4, np.int32)
            k += 1
            if k % 1000 == 0:
                for j in range(k - 1000, k):
                    cache.pop(("test", j), None)

    def count():
        while time.perf_counter() < stop:
            try:
                _decoder._layout_bytes(lay)
            except RuntimeError as e:
                errors.append(e)
                return
    ts = [threading.Thread(target=add), threading.Thread(target=count)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for k in [k for k in g.__dict__.get("_hostcache", {}) if isinstance(k, tuple) and k[:1] == ("test",)]:
        g.__dict__["_hostcache"].pop(k, None)
    assert not errors, errors


def test_count_bound_is_exact_on_the_self_check_files():
    from exact_gpu_jpeg2000 import _codestream, _geometry
    for case in _selfcheck_data.CASES:
        cs = _codestream.parse(base64.b64decode(case[3]))[1]
        ncb, npk, _ = _decoder._count_bound(cs)
        g = _geometry.build(cs)
        assert ncb == len(g.cb["tc"]), (case[0], ncb, len(g.cb["tc"]))


def test_list_with_cpu_below_is_an_error():
    try:
        ej2k.decode([cs0(), cs0()], cpu_below=0)
        raise AssertionError("no error")
    except TypeError:
        pass


def test_cpu_route_never_wraps_values():
    a = np.array([[0, 300]], np.int32)
    assert ej2k._narrow(a, np.dtype(np.uint8)).dtype == np.int32
    assert ej2k._narrow(np.array([[0, 255]], np.int32), np.dtype(np.uint8)).dtype == np.uint8


def test_shipped_routing_examples_are_valid():
    # the examples measured on the development machine must pass the check the library applies to them (a value
    # rounded to 0 made the library ignore the whole set, 2026-12-01)
    assert _route.DEFAULTS is not None and _route._valid(_route.DEFAULTS), "routing defaults rejected"
    assert _route.DEFAULTS["version"] == _route.VERSION


def test_environment_typo_does_not_raise():
    from exact_gpu_jpeg2000 import _env
    import warnings
    for bad, kind in (("80%", int), ("four", int), ("nan", float), ("inf", float), ("-inf", float)):
        os.environ["EJ2K_TEST_NUMBER"] = bad
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            assert _env.num("EJ2K_TEST_NUMBER", 7, kind, 0) == 7, bad
    del os.environ["EJ2K_TEST_NUMBER"]
    os.environ["EJ2K_CPU_BELOW"] = "inf"
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert _route.pinned() is None
    del os.environ["EJ2K_CPU_BELOW"]


def test_settings_with_bad_values_are_ignored():
    s = json.loads(json.dumps(_route.DEFAULTS))
    for bad in ("x", float("inf"), -1):
        t = dict(s, cpu1_max_samples=bad)
        assert not _route._valid(t), bad
    t = json.loads(json.dumps(s))
    t["points"]["53"][0]["gpu"] = float("inf")
    assert not _route._valid(t)


# ---------------------------------------------------------------- GPU: decodes that overlap

def test_overlapping_decodes_on_the_queued_tier1_kernel():
    """Four threads decode a lossy image of more than 960 code-blocks with the one-block-per-warp kernel (its blocks
    come from a queue) at the same time: every result equals OpenJPEG's (the queue is per launch)."""
    import threading
    from PIL import Image
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:1536, 0:2048]
    img = np.stack([(127 + 100 * np.sin(x * 0.01 + c) * np.cos(y * 0.013)
                     + rng.normal(0, 20, x.shape)).clip(0, 255) for c in range(3)], 2).astype(np.uint8)
    datas = []
    for rate in (8, 12, 20, 30):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG2000", no_jp2=True, irreversible=True,
                                  quality_mode="rates", quality_layers=[rate])
        datas.append(buf.getvalue())
    refs = [_openjpeg.decode(d).comps for d in datas]
    assert len(_decoder.prepare(datas[0]).g.cb["tc"]) > _decoder.T1_WPB_SLOTS
    bad = []

    def work(k):
        for r in range(6):
            i = (k + r) % len(datas)
            g = _decoder.decode_gpu(datas[i], t1_route="wpb")
            if not all(np.array_equal(a.get(), b) for a, b in zip(g.components, refs[i])):
                bad.append((k, r, i))
    ts = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not bad, bad


def test_tables_dropped_while_other_streams_decode():
    """Four threads, each on its own CUDA stream, decode files of one layout while another thread keeps dropping the
    layout cache's GPU tables (as check_budget does when memory runs short): every result equals OpenJPEG's (each
    decode holds the tables it reads until it returns)."""
    import threading
    import time
    import cupy as cp
    from PIL import Image
    rng = np.random.default_rng(5)
    y, x = np.mgrid[0:1024, 0:1536]
    img = np.stack([(127 + 100 * np.sin(x * 0.012 + c) * np.cos(y * 0.011)
                     + rng.normal(0, 25, x.shape)).clip(0, 255) for c in range(3)], 2).astype(np.uint8)
    datas = []
    for rate in (6, 10, 16, 24):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG2000", no_jp2=True, irreversible=True,
                                  quality_mode="rates", quality_layers=[rate])
        datas.append(buf.getvalue())
    refs = [_openjpeg.decode(d).comps for d in datas]
    bad, stop = [], [False]

    def dropper():
        while not stop[0]:
            _decoder.drop_device_tables()
            time.sleep(0.0005)

    def work(k):
        with cp.cuda.Stream(non_blocking=True):
            for r in range(8):
                i = (k + r) % len(datas)
                g = _decoder.decode_gpu(datas[i])
                if not all(np.array_equal(a.get(), b) for a, b in zip(g.components, refs[i])):
                    bad.append((k, r, i))
    d = threading.Thread(target=dropper)
    d.start()
    ts = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stop[0] = True
    d.join()
    assert not bad, bad


def test_dropped_tables_are_not_reused_under_a_queued_kernel():
    """The use-after-free the code re-audit found, made deterministic: the layout's GPU tables are uploaded on stream
    S1; a decode then runs on stream S2 behind a kernel that keeps S2 busy for a moment, and as soon as its Tier-1
    kernel is queued the cached tables are dropped and blocks of the same sizes are taken on S1 and zeroed by a kernel
    (that runs at once, before the queued kernel; CuPy hands a freed block to the next allocation on the stream it
    came from). If the tables were freed with the cache, the Tier-1 kernel reads zeros; the decode must hold them, so
    the samples stay OpenJPEG's."""
    import cupy as cp
    from PIL import Image
    rng = np.random.default_rng(9)
    y, x = np.mgrid[0:768, 0:1024]
    img = np.stack([(127 + 90 * np.sin(x * 0.02 + c) * np.cos(y * 0.017)
                     + rng.normal(0, 25, x.shape)).clip(0, 255) for c in range(3)], 2).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG2000", no_jp2=True, irreversible=True, quality_mode="rates",
                              quality_layers=[10])
    data = buf.getvalue()
    ref = _openjpeg.decode(data).comps
    spin = cp.RawKernel(r"""extern "C" __global__ void spin(long long n) {
        long long t0 = clock64(); while (clock64() - t0 < n) { } }""", "spin")
    zero = cp.RawKernel(r"""extern "C" __global__ void zero(unsigned char *a, long long n) {
        for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) a[i] = 0; }""",
                        "zero")
    s1, s2 = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
    warm = cp.empty(16, cp.uint8)                            # both kernels compiled and loaded before the race
    zero((1,), (32,), (warm, np.int64(16)))
    spin((1,), (1,), (np.int64(10),))
    cp.cuda.Device().synchronize()
    _decoder.drop_device_tables()
    with s1:
        _decoder.decode_gpu(data, t1_route="wpb")            # uploads the layout's tables on S1
        s1.synchronize()
    real = _decoder._t1_launch
    junk = []

    def launch_then_drop(*a, **k):
        r = real(*a, **k)
        g = a[10]                                            # the geometry (see _t1_launch's arguments)
        sizes = [int(v.nbytes) for v in g.__dict__.get("_devcache", {}).values() if hasattr(v, "nbytes")]
        _decoder.drop_device_tables()
        with s1:
            for n in sizes * 4:
                j = cp.empty(max(n, 1), cp.uint8)
                zero((8,), (256,), (j, np.int64(j.size)))
                junk.append(j)
        return r
    try:
        _decoder._t1_launch = launch_then_drop
        with s2:
            spin((1,), (1,), (np.int64(600_000_000),))      # about 0.3 s on a GTX 1070: the Tier-1 kernel waits
            img = _decoder.decode_gpu(data, t1_route="wpb")
            comps = [c.get() for c in img.components]
    finally:
        _decoder._t1_launch = real
        cp.cuda.Device().synchronize()
        junk.clear()
    assert all(np.array_equal(a, b) for a, b in zip(comps, ref)), "a dropped table was reused under the kernel"


# ---------------------------------------------------------------- GPU: the final audit's small points

def test_device_report_shows_split_head_zero():
    """EJ2K_T1_SPLIT_HEAD=0 (never split) is reported as such, not as the default (0 is falsy)."""
    real = _decoder.T1_SPLIT_HEAD
    try:
        _decoder.T1_SPLIT_HEAD = 0
        zero = ej2k.device_report()["routes"]["tier1_lossy_head_on_shared_memory"]["code_blocks"]
        _decoder.T1_SPLIT_HEAD = None
        default = ej2k.device_report()["routes"]["tier1_lossy_head_on_shared_memory"]["code_blocks"]
        _decoder.T1_SPLIT_HEAD = 6
        pinned = ej2k.device_report()["routes"]["tier1_lossy_head_on_shared_memory"]["code_blocks"]
    finally:
        _decoder.T1_SPLIT_HEAD = real
    assert str(zero).startswith("never"), zero
    assert str(default).startswith("8 up to"), default
    assert pinned == 6, pinned


def test_first_self_check_call_runs_the_check_once():
    """self_check() as a process's first call runs the check once, not once in _gpu_available() and again after it
    (a fresh process, so the check has not run yet)."""
    code = ("import os, sys; os.environ['EJ2K_NO_MEASURE'] = '1'; sys.path.insert(0, %r)\n"
            "import exact_gpu_jpeg2000 as e\n"
            "n = [0]; real = e._run_self_check\n"
            "def counted():\n    n[0] += 1\n    return real()\n"
            "e._run_self_check = counted\n"
            "r = e.self_check(); assert r['passed'], r; assert n[0] == 1, n[0]\n"
            "r = e.self_check(); assert r['passed'], r; assert n[0] == 2, n[0]\n"   # an explicit call runs it again
            "print('once')\n") % os.path.join(HERE, "..", "src")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and "once" in p.stdout, p.stdout + p.stderr


if __name__ == "__main__":
    # every test runs; a failure prints its name and full traceback (not only the first one), exit code 1 at the end
    import traceback
    failed = []
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok", name, flush=True)
            except BaseException:                  # noqa: BLE001
                failed.append(name)
                print("FAILED", name, flush=True)
                traceback.print_exc()
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)
