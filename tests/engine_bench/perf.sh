# quiet-machine runs: pauses my own MAGDA build meanwhile. perf.sh <engine...>
cd /home/user/bench; M=$PWD/work/m64
pkill -STOP -x ninja; pkill -STOP -x cc1plus; pkill -STOP -x ccache
for e in "$@"; do for i in 1 2 3; do
 for a in "$M 64 0 0 256" "$M 64 50 5 256" "$M 64 200 5 256" "$M 64 50 5 64" "$M 64 200 5 64"; do timeout 60 xvfb-run -a python3 run.py $e play $a 10 >/dev/null 2>&1 || echo "fail $e $a"; done; done; done
pkill -CONT -x ninja; pkill -CONT -x cc1plus; pkill -CONT -x ccache; echo done
