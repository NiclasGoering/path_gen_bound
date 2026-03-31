#!/bin/bash
set -e

mkdir -p dd_results_multiseed

# GPU 0
(python /home/goring/path_gen_bound/dd2/dd2.py train --width 5.0 --noise 0.0000 --seed 42 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 5.0 --noise 0.0000 --seed 44 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 5.0 --noise 0.1000 --seed 43 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 5.0 --noise 0.2000 --seed 42 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 5.0 --noise 0.2000 --seed 44 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4.5 --noise 0.0000 --seed 44 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4.5 --noise 0.1000 --seed 43 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4.5 --noise 0.2000 --seed 42 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4.5 --noise 0.2000 --seed 44 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3.5 --noise 0.0000 --seed 43 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3.5 --noise 0.1000 --seed 42 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3.5 --noise 0.1000 --seed 44 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3.5 --noise 0.2000 --seed 43 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 2.5 --noise 0.0000 --seed 42 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 2.5 --noise 0.0000 --seed 43 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 2.5 --noise 0.1000 --seed 42 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 2.5 --noise 0.1000 --seed 44 --gpu 0 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 2.5 --noise 0.2000 --seed 43 --gpu 0) &
PID_0=$!

# GPU 1
(python /home/goring/path_gen_bound/dd2/dd2.py train --width 5.0 --noise 0.0000 --seed 43 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 5.0 --noise 0.1000 --seed 42 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 5.0 --noise 0.1000 --seed 44 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 5.0 --noise 0.2000 --seed 43 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4.5 --noise 0.0000 --seed 42 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4.5 --noise 0.0000 --seed 43 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4.5 --noise 0.1000 --seed 42 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4.5 --noise 0.1000 --seed 44 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 4.5 --noise 0.2000 --seed 43 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3.5 --noise 0.0000 --seed 42 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3.5 --noise 0.0000 --seed 44 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3.5 --noise 0.1000 --seed 43 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3.5 --noise 0.2000 --seed 42 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 3.5 --noise 0.2000 --seed 44 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 2.5 --noise 0.0000 --seed 44 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 2.5 --noise 0.1000 --seed 43 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 2.5 --noise 0.2000 --seed 42 --gpu 1 && \
    python /home/goring/path_gen_bound/dd2/dd2.py train --width 2.5 --noise 0.2000 --seed 44 --gpu 1) &
PID_1=$!

# Wait for all workers
wait $PID_0 && echo 'GPU 0 done' || echo 'GPU 0 FAILED'
wait $PID_1 && echo 'GPU 1 done' || echo 'GPU 1 FAILED'

python /home/goring/path_gen_bound/dd2/dd2.py aggregate
echo 'All done.'
