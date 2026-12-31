# interleaved so that a noisy minute on the host hits every engine. round.sh <rounds> <configs...>
cd /home/user/bench; M=$PWD/work/m64; n=$1; shift
for i in $(seq $n); do for a in "$@"; do for e in te ardour magda; do timeout 60 xvfb-run -a python3 run.py $e play $M $a >/dev/null 2>&1 || echo "fail $e $a"; done; done; done
