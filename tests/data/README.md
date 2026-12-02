# Test data

| file | bytes | SHA-256 | made by | what it tests |
|---|---|---|---|---|
| `tnsot_020.j2k` | 3,050 | a049b1f32c55a973b8c3b115bd6d618d8610663c9e9ee481baa2c44249136d31 | `tools/make_tnsot_test.py` | one tile in three tile-parts whose TNsot fields read 0, 2, 0: OpenJPEG stops after the second part (its samples differ from those of the same file with TNsot 3, 3, 3 in 3,874 of 4,096 places), so the library declines the file (`tests/test_audit_regressions.py`) |

Every file here is made by a script of this repository from a synthetic pattern (no photograph or third-party
content), with OpenJPEG 2.5.4's `opj_compress`; running the script again gives the same bytes.
