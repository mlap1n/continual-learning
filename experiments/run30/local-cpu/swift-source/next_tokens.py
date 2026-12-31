def next_tokens(windows):
    """Return model inputs and aligned next-token labels."""
    if windows.ndim != 2 or windows.size(1) < 2:
        raise ValueError("expected a batch of token windows with at least two columns")
    return windows[:, :-1], windows[:, 1:]
