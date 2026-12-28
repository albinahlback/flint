/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "slp.h"
#include "jit.h"

/* Minimum cuts, by Dinic's algorithm: as long as t can be reached from s, the levels of
 * nodes by their distance from s, and then paths from level to level until there are no more.
 * Edge e and e ^ 1 are one another's reverse. */

void
_slp_flow_init(slp_flow_struct * f, slong nr_nodes, slong max_edges, slp_arena_ptr a)
{
    slong k;

    f->nr_nodes = nr_nodes;
    f->nr_edges = 0;
    f->max_edges = 2 * max_edges;
    f->a = a;
    f->head = _slp_arena_alloc(a, nr_nodes * sizeof(slong));
    f->to = _slp_arena_alloc(a, (f->max_edges + 1) * sizeof(slong));
    f->next = _slp_arena_alloc(a, (f->max_edges + 1) * sizeof(slong));
    f->cap = _slp_arena_alloc(a, (f->max_edges + 1) * sizeof(slong));
    for (k = 0; k < nr_nodes; k++)
        f->head[k] = -1;
}

void
_slp_flow_edge(slp_flow_struct * f, slong u, slong v, slong cap)
{
    int k;

    FLINT_ASSERT(f->nr_edges + 2 <= f->max_edges);
    for (k = 0; k < 2; k++)
    {
        slong e = f->nr_edges++;

        f->to[e] = (k == 0) ? v : u;
        f->cap[e] = (k == 0) ? cap : 0;
        f->next[e] = f->head[(k == 0) ? u : v];
        f->head[(k == 0) ? u : v] = e;
    }
}

/* Sets level to the distances from s, or -1; queue has room for all nodes. */
static void
_levels(slong * level, slong * queue, const slp_flow_struct * f, slong s)
{
    slong k, e, n = 1;

    for (k = 0; k < f->nr_nodes; k++)
        level[k] = -1;
    level[s] = 0;
    queue[0] = s;
    for (k = 0; k < n; k++)
        for (e = f->head[queue[k]]; e != -1; e = f->next[e])
            if (f->cap[e] != 0 && level[f->to[e]] == -1)
            {
                level[f->to[e]] = level[queue[k]] + 1;
                queue[n++] = f->to[e];
            }
}

slong
_slp_flow_cut(uint8_t * side, slp_flow_struct * f, slong s, slong t)
{
    slong * level = _slp_arena_alloc(f->a, f->nr_nodes * sizeof(slong));
    slong * at = _slp_arena_alloc(f->a, f->nr_nodes * sizeof(slong));
    slong * path = _slp_arena_alloc(f->a, f->nr_nodes * sizeof(slong));
    slong k, n, v, e, sum = 0;

    while (_levels(level, path, f, s), level[t] != -1)
    {
        for (k = 0; k < f->nr_nodes; k++)
            at[k] = f->head[k];

        /* (path: the n edges from s to v) */
        for (v = s, n = 0; ; )
        {
            if (v == t)
            {
                slong c = WORD_MAX, first = 0;

                for (k = 0; k < n; k++)
                    if (f->cap[path[k]] < c)
                    {
                        c = f->cap[path[k]];
                        first = k;
                    }
                for (k = 0; k < n; k++)
                {
                    f->cap[path[k]] -= c;
                    f->cap[path[k] ^ 1] += c;
                }
                sum += c;
                /* on from where it is first full */
                n = first;
                v = f->to[path[n] ^ 1];
                continue;
            }

            for (e = at[v]; e != -1; e = f->next[e])
                if (f->cap[e] != 0 && level[f->to[e]] == level[v] + 1)
                    break;
            at[v] = e;
            if (e != -1)
            {
                path[n++] = e;
                v = f->to[e];
            }
            else if (n == 0)
                break;
            else
            {
                /* (nothing goes through v any more) */
                level[v] = -1;
                v = f->to[path[--n] ^ 1];
            }
        }
    }

    for (k = 0; k < f->nr_nodes; k++)
        side[k] = (level[k] != -1);
    return sum;
}
