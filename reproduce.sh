#!/bin/bash
# Runs the tests and every experiment at the paper configuration (--full where an experiment has one).
set -u
python -m pytest -m "not market_data" -q
for n in 1 2 3 4 5 6 7; do python -m exp.exp$n --full; done
python -m exp.exp8
python -m exp.exp9
python -m exp.exp10
python -m exp.exp11
