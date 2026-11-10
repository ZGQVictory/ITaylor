import functools, runpy, sys, time
sys.path.insert(0, sys.argv.pop(1))
import pymesh
def timed(name, function):
    @functools.wraps(function)
    def call(*args, **kwargs):
        print('[mesh] start ' + name, flush=True)
        start = time.monotonic()
        result = function(*args, **kwargs)
        print('[mesh] done %s (%.2fs)' % (name, time.monotonic()-start), flush=True)
        return result
    return call
for name in ('remove_duplicated_vertices', 'remove_degenerated_triangles',
             'split_long_edges', 'collapse_short_edges', 'remove_obtuse_triangles',
             'resolve_self_intersection', 'remove_duplicated_faces',
             'compute_outer_hull', 'remove_isolated_vertices'):
    setattr(pymesh, name, timed(name, getattr(pymesh, name)))
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
