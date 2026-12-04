"""BitNet CLI thread option resolution."""


def resolve_thread_counts(args, available_cpus):
    legacy = 1 if args.threads is None else args.threads
    native = legacy if args.native_threads is None else args.native_threads
    intra = legacy if args.torch_threads is None else args.torch_threads
    interop = args.torch_interop_threads
    if any(type(value) is not int or value < 1 for value in (native, intra)):
        raise ValueError("Native and PyTorch intra-op thread counts must be positive")
    if interop is not None and (type(interop) is not int or interop < 1):
        raise ValueError("PyTorch inter-op thread count must be positive")
    if native > available_cpus or intra > available_cpus:
        raise ValueError(
            f"Native and PyTorch thread counts cannot exceed {available_cpus} available CPUs"
        )
    return native, intra, interop


def configure_torch_threads(torch, intra_threads, interop_threads=None):
    torch.set_num_threads(intra_threads)
    if interop_threads is not None:
        try:
            torch.set_num_interop_threads(interop_threads)
        except RuntimeError as error:
            raise RuntimeError(
                "PyTorch inter-op threads must be configured before any parallel work; start a fresh process"
            ) from error
    return torch.get_num_threads(), torch.get_num_interop_threads()
