#!/bin/bash
set -e

mkdir -p dd_results

# GPU 0: widths [64]
(python /home/goring/path_gen_bound/dd2/dd2.py train --width 64 --gpu 0) &
PID0=$!

# GPU 1: widths [1, 3, 8, 10, 13, 16, 19, 56]
(python /home/goring/path_gen_bound/dd2/dd2.py train --width 1 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 8 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 10 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 13 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 16 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 19 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 56 --gpu 1) &
PID1=$!

# GPU 2: widths [2, 4, 6, 11, 12, 17, 20, 28, 48]
(python /home/goring/path_gen_bound/dd2/dd2.py train --width 2 --gpu 2 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4 --gpu 2 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 6 --gpu 2 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 11 --gpu 2 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 12 --gpu 2 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 17 --gpu 2 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 20 --gpu 2 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 28 --gpu 2 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 48 --gpu 2) &
PID2=$!

# GPU 3: widths [5, 7, 9, 14, 15, 18, 24, 32, 40]
(python /home/goring/path_gen_bound/dd2/dd2.py train --width 5 --gpu 3 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 7 --gpu 3 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 9 --gpu 3 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 14 --gpu 3 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 15 --gpu 3 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 18 --gpu 3 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 24 --gpu 3 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 32 --gpu 3 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 40 --gpu 3) &
PID3=$!

# Wait for all GPUs
wait $PID0 && echo 'GPU 0 done' || echo 'GPU 0 FAILED'
wait $PID1 && echo 'GPU 1 done' || echo 'GPU 1 FAILED'
wait $PID2 && echo 'GPU 2 done' || echo 'GPU 2 FAILED'
wait $PID3 && echo 'GPU 3 done' || echo 'GPU 3 FAILED'

echo 'All done. Run: python /home/goring/path_gen_bound/dd2/dd2.py aggregate'
