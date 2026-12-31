cp /home/user/bench/ardour/ardbench.cc /home/user/engines/ardour/session_utils/; cd /home/user/engines/ardour; ./waf -j4 build --targets=ardour9-ardbench 2>&1 | grep -E "error|finished"
