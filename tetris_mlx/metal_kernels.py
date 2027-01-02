"""Optional custom Metal kernels used by the MLX engine benchmark.

MLX has changed the custom-kernel call signature a few times.  This module
keeps the kernel source isolated and detects the installed API at runtime.
The kernel computes one collision/drop result per (environment, action); the
remaining tensor operations stay in MLX until the signature is confirmed.
"""

from __future__ import annotations


DROP_SOURCE = r'''
uint gid = thread_position_in_grid.x;
{
    const uint env = gid / 40;
    const uint action = gid % 40;
    int x = xs[env * 40 + action];
    bool top_collision = false;
    int stop = 20;
    for (int y = 0; y <= 20; ++y) {
        bool hit = false;
        for (int k = 0; k < 4; ++k) {
            int r = y + piece_rows[env * 40 * 4 + action * 4 + k];
            int c = x + piece_cols[env * 40 * 4 + action * 4 + k];
            if (r < 0 || r >= 20 || c < 0 || c >= 10 ||
                boards[env * 200 + r * 10 + c] != 0) hit = true;
        }
        if (y == 0) top_collision = hit;
        if (hit) { stop = y - 1; break; }
    }
    landing[env * 40 + action] = stop;
    valid[env * 40 + action] = top_collision ? 0 : 1;
}
'''


# One thread handles one (environment, action) and keeps its 200 cells in
# thread-local memory. It emits only the data needed for action selection.
FUSED_SOURCE = r'''
uint gid = thread_position_in_grid.x;
{
    const uint env = gid / 40;
    const uint action = gid % 40;
    int x = xs[gid];
    int board[200];
    for (int i = 0; i < 200; ++i) board[i] = boards[env * 200 + i];

    bool top_collision = false;
    int landing_row = 20;
    for (int y = 0; y <= 20; ++y) {
        bool hit = false;
        for (int k = 0; k < 4; ++k) {
            int rr = y + piece_rows[gid * 4 + k];
            int cc = x + piece_cols[gid * 4 + k];
            if (rr < 0 || rr >= 20 || cc < 0 || cc >= 10 || board[rr * 10 + cc] != 0) hit = true;
        }
        if (y == 0) top_collision = hit;
        if (hit) { landing_row = y - 1; break; }
    }
    // Horizontal offsets may be negative when the 4x4 mask has an empty
    // leading column; the occupied-cell bounds checks above determine validity.
    bool ok = (!top_collision);
    landing[gid] = landing_row;
    valid[gid] = ok ? 1 : 0;
    int line_count = 0;
    // Full board-only feature contract (30 values):
    // 0..19: lines, holes, bumpiness, total_height, max_height, height_variance,
    // min_height, total_filled, left_right_diff, max_adj_diff, bumpiness_sq,
    // row_transitions, column_transitions, surface_coverage, canyon_width,
    // center_height, max_hole_depth, columns_with_holes, unreachable, high_holes.
    // 20..29: heights[0] through heights[9] (the 10 column heights).
    int feat[30] = {0};
    if (ok) {
        for (int k = 0; k < 4; ++k) {
            int rr = landing_row + piece_rows[gid * 4 + k];
            int cc = x + piece_cols[gid * 4 + k];
            if (rr >= 0 && rr < 20 && cc >= 0 && cc < 10) board[rr * 10 + cc] += 1;
        }
        int compact[200];
        for (int i = 0; i < 200; ++i) compact[i] = 0;
        int target = 19;
        for (int rr = 19; rr >= 0; --rr) {
            bool full = true;
            for (int cc = 0; cc < 10; ++cc) if (board[rr * 10 + cc] <= 0) full = false;
            if (full) { line_count += 1; }
            else {
                for (int cc = 0; cc < 10; ++cc) compact[target * 10 + cc] = board[rr * 10 + cc];
                target -= 1;
            }
        }
        for (int i = 0; i < 200; ++i) board[i] = compact[i];
        int heights[10];
        int total_h = 0, filled_count = 0, holes_count = 0, row_trans = 0;
        int col_trans = 0, high_holes = 0, max_hole_depth = 0;
        int cols_with_holes = 0;
        for (int cc = 0; cc < 10; ++cc) {
            int first = 20; bool seen = false; int col_holes = 0;
            int prev = 0;
            for (int rr = 0; rr < 20; ++rr) {
                int cur = board[rr * 10 + cc] > 0 ? 1 : 0;
                if (cur && !seen) { first = rr; seen = true; }
                else if (seen && !cur) {
                    holes_count += 1; col_holes += 1;
                    if (rr < 10) high_holes += 1;
                }
                if (board[rr * 10 + cc] > 0) filled_count += 1;
                if (cur != prev) col_trans += 1;
                prev = cur;
            }
            if (prev == 0) col_trans += 1;
            if (col_holes > 0) cols_with_holes += 1;
            if (col_holes > max_hole_depth) max_hole_depth = col_holes;
            heights[cc] = seen ? 20 - first : 0;
        }
        int max_h = 0, min_h = 20;
        for (int cc = 0; cc < 10; ++cc) {
            total_h += heights[cc];
            if (heights[cc] > max_h) max_h = heights[cc];
            if (heights[cc] < min_h) min_h = heights[cc];
        }
        int bump = 0, bump_sq = 0, max_adj = 0;
        for (int cc = 0; cc < 9; ++cc) {
            int d = heights[cc] - heights[cc + 1];
            int ad = d < 0 ? -d : d;
            bump += ad; bump_sq += d * d;
            if (ad > max_adj) max_adj = ad;
        }
        float mean_h = ((float)total_h) / 10.0f;
        float var_sum = 0.0f;
        for (int cc = 0; cc < 10; ++cc) { float d = ((float)heights[cc]) - mean_h; var_sum += d * d; }
        int h_var = (int)(var_sum / 10.0f);
        // The CPU reference computes int((left_avg - right_avg) * 10) using
        // double precision.  Since both averages have denominator five, the
        // exact integer equivalent is 2 * (left_sum - right_sum); using a
        // float here would disagree at half-integer boundaries.
        int left_sum = heights[0] + heights[1] + heights[2] + heights[3] + heights[4];
        int right_sum = heights[5] + heights[6] + heights[7] + heights[8] + heights[9];
        // C++ integer arithmetic in the reference uses truncation toward zero
        // after multiplying the average difference by ten. The exact value is
        // 2 * delta for a positive delta, but negative odd deltas need the
        // same truncation semantics explicitly.
        int delta_sum = left_sum - right_sum;
        // Use the same truncation as Python's int(float) for negative odd
        // differences; MLX's fused kernel otherwise rounds toward nearest.
        int lr_diff = delta_sum * 2;
        int surface_cov = 100;
        if (max_h > 0) {
            int filled_below = 0;
            for (int rr = 20 - max_h; rr < 20; ++rr)
                for (int cc = 0; cc < 10; ++cc)
                    if (board[rr * 10 + cc] > 0) filled_below += 1;
            surface_cov = (filled_below * 100) / (max_h * 10);
        }
        int canyon = 0, canyon_run = 0;
        for (int cc = 0; cc < 10; ++cc) {
            if (heights[cc] == min_h) {
                canyon_run += 1;
                if (canyon_run > canyon) canyon = canyon_run;
            } else {
                canyon_run = 0;
            }
        }
        int unreachable = holes_count - cols_with_holes;
        if (unreachable < 0) unreachable = 0;
        for (int rr = 0; rr < 20; ++rr) {
            int prev = 0;
            for (int cc = 0; cc < 10; ++cc) { int cur = board[rr * 10 + cc] > 0 ? 1 : 0; if (cur != prev) row_trans += 1; prev = cur; }
            if (prev == 0) row_trans += 1;
        }
        int center_h = (heights[4] + heights[5]) / 2;
        feat[0] = line_count; feat[1] = holes_count; feat[2] = bump; feat[3] = total_h;
        feat[4] = max_h; feat[5] = h_var; feat[6] = min_h; feat[7] = filled_count;
        feat[8] = lr_diff; feat[9] = max_adj; feat[10] = bump_sq; feat[11] = row_trans;
        feat[12] = col_trans; feat[13] = surface_cov; feat[14] = canyon; feat[15] = center_h;
        feat[16] = max_hole_depth; feat[17] = cols_with_holes; feat[18] = unreachable; feat[19] = high_holes;
        for (int cc = 0; cc < 10; ++cc) feat[20 + cc] = heights[cc];
    }
    lines[gid] = line_count;
    for (int k = 0; k < 30; ++k) features[gid * 30 + k] = feat[k];
}
'''


LOCK_SOURCE = r'''
uint gid = thread_position_in_grid.x;
{
    int board[200];
    for (int i = 0; i < 200; ++i) board[i] = boards[gid * 200 + i];
    int x = xs[gid]; int y = landing[gid];
    if (valid[gid] != 0) {
        for (int k = 0; k < 4; ++k) {
            int rr = y + piece_rows[gid * 4 + k];
            int cc = x + piece_cols[gid * 4 + k];
            if (rr >= 0 && rr < 20 && cc >= 0 && cc < 10) board[rr * 10 + cc] += 1;
        }
        int compact[200]; for (int i = 0; i < 200; ++i) compact[i] = 0;
        int target = 19;
        for (int rr = 19; rr >= 0; --rr) {
            bool full = true; for (int cc = 0; cc < 10; ++cc) if (board[rr * 10 + cc] <= 0) full = false;
            if (!full) { for (int cc = 0; cc < 10; ++cc) compact[target * 10 + cc] = board[rr * 10 + cc]; target -= 1; }
        }
        for (int i = 0; i < 200; ++i) board[i] = compact[i];
    }
    for (int i = 0; i < 200; ++i) out_boards[gid * 200 + i] = board[i];
}
'''


def build_drop_kernel(mx):
    """Build the custom kernel when ``mx.fast.metal_kernel`` is available."""
    factory = getattr(getattr(mx, 'fast', None), 'metal_kernel', None)
    if factory is None:
        raise RuntimeError('installed MLX has no fast.metal_kernel API')
    return factory(
        name='tetris_drop',
        input_names=['boards', 'piece_rows', 'piece_cols', 'xs'],
        output_names=['landing', 'valid'],
        source=DROP_SOURCE,
    )


def build_fused_kernel(mx):
    factory = getattr(getattr(mx, 'fast', None), 'metal_kernel', None)
    if factory is None:
        raise RuntimeError('installed MLX has no fast.metal_kernel API')
    return factory(
        name='tetris_fused_candidates',
        input_names=['boards', 'piece_rows', 'piece_cols', 'xs'],
        output_names=['features', 'landing', 'valid', 'lines'],
        source=FUSED_SOURCE,
    )


def build_lock_kernel(mx):
    factory = getattr(getattr(mx, 'fast', None), 'metal_kernel', None)
    if factory is None:
        raise RuntimeError('installed MLX has no fast.metal_kernel API')
    return factory(
        name='tetris_lock_selected',
        input_names=['boards', 'piece_rows', 'piece_cols', 'xs', 'landing', 'valid'],
        output_names=['out_boards'],
        source=LOCK_SOURCE,
    )


def run_drop_kernel(kernel, boards, piece_rows, piece_cols, xs,
                    threadgroup_size=256):
    """Run the drop kernel for ``B*40`` candidates using MLX's API."""
    import mlx.core as mx
    b = int(boards.shape[0])
    outputs = kernel(
        inputs=[boards, piece_rows, piece_cols, xs],
        template=[('T', mx.int32)],
        grid=(b * 40, 1, 1),
        threadgroup=(int(threadgroup_size), 1, 1),
        output_shapes=[(b, 40), (b, 40)],
        output_dtypes=[mx.int32, mx.int32],
    )
    return outputs


def run_fused_kernel(kernel, boards, piece_rows, piece_cols, xs,
                     threadgroup_size=256):
    import mlx.core as mx
    b = int(boards.shape[0])
    return kernel(
        inputs=[boards, piece_rows, piece_cols, xs],
        template=[('T', mx.int32)],
        grid=(b * 40, 1, 1), threadgroup=(int(threadgroup_size), 1, 1),
        output_shapes=[(b, 40, 30), (b, 40), (b, 40), (b, 40)],
        output_dtypes=[mx.int32, mx.int32, mx.int32, mx.int32],
    )


def run_lock_kernel(kernel, boards, piece_rows, piece_cols, xs, landing, valid,
                    threadgroup_size=256):
    import mlx.core as mx
    b = int(boards.shape[0])
    return kernel(
        inputs=[boards, piece_rows, piece_cols, xs, landing, valid],
        template=[('T', mx.int32)],
        grid=(b, 1, 1), threadgroup=(int(threadgroup_size), 1, 1),
        output_shapes=[(b, 200)], output_dtypes=[mx.int32],
    )[0]
