"""Run main.py under cProfile (and optionally torch.profiler) and save the stats.
  python tools/prof/profile_run.py OUT_PREFIX [--torch] -- <main.py args>
Writes OUT_PREFIX.pstats, OUT_PREFIX.txt (top functions) and, with --torch, OUT_PREFIX.torch.txt."""
import cProfile, pstats, runpy, sys, io, os
sys.path.insert(0, os.path.dirname(os.path.abspath("main.py")))

argv = sys.argv[1:]
sep = argv.index("--")
opts, main_args = argv[:sep], argv[sep + 1:]
prefix, use_torch = opts[0], "--torch" in opts
sys.argv = ["main.py"] + main_args

prof = cProfile.Profile()
tp = None
if use_torch:
    import torch
    from torch.profiler import profile, ProfilerActivity
    tp = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False,
                 with_stack=False, profile_memory=False)
    tp.__enter__()
prof.enable()
try:
    runpy.run_path("main.py", run_name="__main__")
except SystemExit:
    pass
finally:
    prof.disable()
    if tp is not None:
        torch.cuda.synchronize()
        tp.__exit__(None, None, None)
        with open(prefix + ".torch.txt", "w") as fh:
            fh.write(tp.key_averages().table(sort_by="cuda_time_total", row_limit=40))
            fh.write("\n\n")
            fh.write(tp.key_averages().table(sort_by="cpu_time_total", row_limit=40))
    prof.dump_stats(prefix + ".pstats")
    s = io.StringIO()
    st = pstats.Stats(prof, stream=s).sort_stats("cumulative")
    st.print_stats(80)
    s.write("\n\n==== by tottime ====\n")
    st.sort_stats("tottime").print_stats(50)
    open(prefix + ".txt", "w").write(s.getvalue())
