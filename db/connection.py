from __future__ import annotations

from contextlib import contextmanager

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2 import pool

from config import config

# A "connection pool" is a set of database connections that are opened once
# and reused, instead of opening a brand new (slow) connection every time
# some code needs to talk to the database. Code "checks out" a connection
# from the pool, uses it, then "checks it back in" so another caller can
# reuse it, rather than closing it for good.
#
# This is a module-level singleton so the whole process shares one pool
# (min 1, max 10 connections) instead of creating a new pool every time
# get_pool() is called. It starts as None and is only created the first
# time it's needed.
_pool: pool.SimpleConnectionPool | None = None


def get_pool() -> pool.SimpleConnectionPool:
    global _pool
    if _pool is None:
        # First call: create the pool. Later calls just reuse it.
        _pool = pool.SimpleConnectionPool(1, 10, dsn=config.database_url)
    return _pool


@contextmanager
def get_connection():
    # Check out ("borrow") a connection from the pool.
    conn = get_pool().getconn()
    # Teaches psycopg2 to adapt Python lists <-> the pgvector `vector` type.
    # Cheap to call repeatedly, so just do it on every checkout.
    register_vector(conn)
    try:
        # Hand the connection to the caller (the code inside the "with" block).
        yield conn
    finally:
        # Check the connection back in ("return" it to the pool) once the
        # caller is done, even if the caller raised an exception. Without
        # this, a failed request would permanently take a connection out of
        # the pool, and eventually there would be none left to hand out.
        get_pool().putconn(conn)
