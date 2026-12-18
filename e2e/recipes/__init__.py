# Arms the LEAP AllReduce (see stragglar_titan.py); each call is a no-op unless its variable is set.
try:
    import stragglar_titan as _st
    _st.install_trampoline()     # STRAGGLAR=1 or STRAGGLAR_FLAT=1
    _st.install_bulk()           # STRAGGLAR_FLAT, STRAGGLAR_POLICY or STRAGGLAR_STEPLOG
    _st.install_flat()           # STRAGGLAR_FLAT=1
    _st.install_steplog()        # STRAGGLAR_STEPLOG=<dir>; installed last (outermost wrappers)
    _st.install_varlen()         # STRAGGLAR_VARLEN=empirical:<lengths.json>,K,cap
except Exception as _e:
    print(f"[stragglar] not armed: {_e!r}", flush=True)
