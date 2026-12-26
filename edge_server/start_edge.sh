#!/usr/bin/env bash
# Starts the edge server. Options are passed on, for example:  bash start_edge.sh --cloud 192.168.1.10
cd "$(dirname "$0")" && exec python3 edge_server.py "$@"
