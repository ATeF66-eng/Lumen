#!/bin/sh
set -eu

# Keep databases, SQLite sidecars, and runtime artifacts private on the host.
umask 077
exec "$@"
