# Contributing

Bug reports are the most useful contribution: a file that decodes differently from OpenJPEG 2.5.4, crashes, hangs,
or is slower than you expected, with the GPU, driver, operating system and the output of
`python -c "import exact_gpu_jpeg2000 as e; print(e.device_report())"`. Security problems (a file that makes a
decode read or write outside its buffers, for example): please follow `SECURITY.md` instead of opening an issue.

Changes to the decoder are held to one rule: the samples stay OpenJPEG 2.5.4's, bit for bit, on every route. A
change is accepted when

- every file under `tests/` passes (each runs as a script, or all at once with `python -m pytest tests`:
  `docs/getting-started.md`, "Run the tests");
- the identity gates and the fuzzing pass in every mode, with no file that was identical before becoming declined
  or different (`python bench/reproduce.py --stages survey,gate,fuzz,concurrency`; `docs/DATASETS.md` says how to
  get the data);
- a speed claim it changes is measured, not estimated, and `tools/doc_numbers.py` passes after the docs are
  updated from the new results.

There is no continuous integration yet: all but two of the test files, and every gate, need an NVIDIA GPU (the gates
also need the data sets), which hosted CI machines do not have, so they are run by hand on the machine described in `docs/CLAIMS.md` before each release. Changes made on other GPUs or on Linux are
welcome; please say which ones you ran them on.
