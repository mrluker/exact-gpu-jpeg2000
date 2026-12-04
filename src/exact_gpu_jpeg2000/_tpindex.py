"""Files on which OpenJPEG 2.5.4 would write past the end of a heap buffer (its tile-part index): refused before it
runs.

A valid TLM marker sizes each tile's tile-part index to the number of tile-parts it lists for that tile
(j2k.c, opj_j2k_build_tp_index_from_tlm). opj_j2k_read_sot grows the index only when a tile-part's TNsot exceeds
that number (and then drops the TLM), so a tile-part with TNsot 0 whose TPsot is at or past the TLM's count is
written past the end by opj_j2k_read_sod (tp_index[current_tpsno].end_header and end_pos). Under AddressSanitizer
this is a heap-buffer-overflow write; in a normal process it can corrupt the heap or end the process.

openjpeg_overflow(data) models what OpenJPEG does up to that write:
- the codestream: a raw one, or the first jp2c box of a JP2 file's top-level box walk;
- the main header as opj_j2k_read_header_procedure steps it (unknown markers skipped two bytes at a time to a known
  one), and the TLM segments as opj_j2k_read_tlm reads them: ST 3, a size that is not a multiple of the entry size,
  or a tile number out of range makes the TLM invalid; with ST 0 the entries are numbered 0, 1, 2...;
- the index build: no entries, or a tile without one, means no index from the TLM;
- the tile-parts from SOT to SOT by Psot, as OpenJPEG reads them. The walk stops at EOC, at the end, after a Psot of
  0 (that tile-part runs to the end), and where opj_j2k_read_sot fails (a tile number out of range, a TPsot that is
  not one more than the tile's previous, a Psot of 1 to 13 other than 12). A TNsot above the tile's TLM count drops
  the TLM, and no write past the index can follow.
Where the walk leaves the chain of SOTs (neither SOT nor EOC where the previous Psot ends), every SOT marker after
that point counts, without the stops above. This is conservative: it may refuse a file OpenJPEG would not overflow
on (OpenJPEG fails on those), never the other way. It matches the exact-jpeg2000-metal predicate (_alloc.py).
Returns a sentence saying why, or None.
"""

_SOT = b"\xff\x90\x00\x0a"
_EOC, _SIZ, _TLM = 0xFFD9, 0xFF51, 0xFF55
# the markers in OpenJPEG 2.5.4's j2k_memory_marker_handler_tab (no JPWL, no JPSEC); any other is unknown
_KNOWN = frozenset((0xFF90, 0xFF52, 0xFF53, 0xFF5E, 0xFF5C, 0xFF5D, 0xFF5F, 0xFF51, 0xFF55, 0xFF57, 0xFF58, 0xFF60,
                    0xFF61, 0xFF91, 0xFF63, 0xFF64, 0xFF74, 0xFF78, 0xFF50, 0xFF59, 0xFF75, 0xFF77))
_JP2_SIGNATURE = b"\x00\x00\x00\x0cjP  \r\n\x87\n"


def _u16(b, o):
    return (b[o] << 8) | b[o + 1]


def _u32(b, o):
    return (b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]


def openjpeg_overflow(data) -> str | None:
    b = bytes(data)
    try:
        s = _codestream_at(b)
        return None if s is None else _overflow(b, s)
    except IndexError:
        return None


def _codestream_at(b):
    """Where OpenJPEG's codestream starts: 0 for a raw codestream, the first jp2c box's contents for JP2."""
    if b[:2] == b"\xff\x4f":
        return 0
    if b[:12] != _JP2_SIGNATURE:
        return None
    p, n = 0, len(b)
    while p + 8 <= n:
        lbox, tbox = _u32(b, p), b[p + 4:p + 8]
        head = 8
        if lbox == 1:
            if p + 16 > n:
                return None
            lbox, head = (_u32(b, p + 8) << 32) | _u32(b, p + 12), 16
        if tbox == b"jp2c":
            return p + head
        if lbox == 0 or lbox < head or p + lbox > n:
            return None                                 # (OpenJPEG fails, or reads no codestream)
        p += lbox
    return None


def _overflow(b, s):
    n = len(b)
    if b[s:s + 2] != b"\xff\x4f":
        return None
    # ---- SIZ: directly after SOC, or after an unknown marker and words below FF00 (opj_j2k_read_unk)
    q = s + 2
    if q + 2 <= n and _u16(b, q) != _SIZ:
        if _u16(b, q) in _KNOWN or _u16(b, q) < 0xFF00:
            return None
        q += 2
        while q + 2 <= n and _u16(b, q) < 0xFF00:
            q += 2
        if q + 2 > n or _u16(b, q) != _SIZ:
            return None
    if q + 42 > n:
        return None
    x1, y1 = _u32(b, q + 6), _u32(b, q + 10)
    tw, th, tx0, ty0 = _u32(b, q + 22), _u32(b, q + 26), _u32(b, q + 30), _u32(b, q + 34)
    if not tw or not th or tx0 >= x1 or ty0 >= y1:
        return None
    ntx, nty = -(-(x1 - tx0) // tw), -(-(y1 - ty0) // th)
    if ntx > 65535 // nty:
        return None                                     # (opj_j2k_read_siz fails)
    tiles = ntx * nty
    # ---- the rest of the main header, to the first SOT
    p = q + 2 + _u16(b, q + 2)
    entries, invalid = [], False
    while True:
        if p + 2 > n:
            return None
        m = _u16(b, p)
        if m < 0xFF00:
            return None                                 # (the main header fails)
        if m not in _KNOWN:                             # opj_j2k_read_unk: two bytes at a time to a known marker
            p += 2
            while p + 2 <= n and (_u16(b, p) < 0xFF00 or _u16(b, p) not in _KNOWN):
                p += 2
            continue
        if b[p:p + 2] == _SOT[:2]:
            break
        if p + 4 > n:
            return None
        ln = _u16(b, p + 2)
        if ln < 2 or p + 2 + ln > n:
            return None
        if m == _TLM:
            if ln < 4:
                return None                             # (opj_j2k_read_tlm fails, and the main header with it)
            if not invalid:
                invalid = not _read_tlm(b, p + 4, ln - 2, entries, tiles)
        p += 2 + ln
    # ---- opj_j2k_build_tp_index_from_tlm
    if invalid or not entries:
        return None
    count = [0] * tiles
    for t in entries:
        count[t] += 1
    if 0 in count:
        return None

    def why(t, tp):
        return (f"OpenJPEG 2.5.4 would write past the end of a heap buffer on this file: tile {t} has a tile-part "
                f"{tp} with TNsot 0, but the TLM marker lists {count[t]} tile-part(s) for it (opj_j2k_read_sod)")

    # ---- the tile-parts, SOT to SOT by Psot
    last = {}
    while p + 12 <= n and b[p:p + 4] == _SOT:
        t, psot, tp, tn = _u16(b, p + 4), _u32(b, p + 6), b[p + 10], b[p + 11]
        if t >= tiles or tp != last.get(t, -1) + 1 or (0 < psot < 14 and psot != 12):
            return None                                 # (opj_j2k_read_sot fails)
        last[t] = tp
        if tn > count[t]:
            return None                                 # (the TLM is dropped; the index grows from here on)
        if tn == 0 and tp >= count[t]:
            return why(t, tp)
        if psot == 0 or p + psot + 2 > n:
            return None                                 # (the last tile-part, read to the end)
        p += psot
    if p + 2 > n or _u16(b, p) == _EOC:
        return None
    # ---- off the chain: every SOT from here counts (conservative)
    p = b.find(_SOT, p)
    while 0 <= p and p + 12 <= n:
        t, tp, tn = _u16(b, p + 4), b[p + 10], b[p + 11]
        if t < tiles and tn == 0 and tp >= count[t]:
            return why(t, tp)
        p = b.find(_SOT, p + 1)
    return None


def _read_tlm(b, q, size, entries, tiles):
    """opj_j2k_read_tlm on one segment (q: Ztlm, size: Ltlm - 2). False when it makes the TLM invalid."""
    stlm = b[q + 1]
    st, sp = (stlm >> 4) & 3, (stlm >> 6) & 1
    if st == 3:
        return False
    size -= 2
    q += 2
    plen = (sp + 1) * 2
    entry = plen + st
    if size % entry:
        return False
    for _ in range(size // entry):
        if st == 0:
            t = len(entries)
        else:
            t = b[q] if st == 1 else _u16(b, q)
            q += st
        if t >= tiles:
            return False
        q += plen
        entries.append(t)
    return True
