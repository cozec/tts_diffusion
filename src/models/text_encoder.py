class SimpleTextEncoder:
    """
    Simple character-level text encoder.
    """
    def __init__(self):
        chars = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?'-"
        self.char2idx = {c: i for i, c in enumerate(chars)}
        self.idx2char = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text):
        """
        Encode string to list of integers.
        """
        return [self.char2idx.get(c, 0) for c in text]

    def decode(self, ids):
        """
        Decode list of integers to string.
        """
        return "".join([self.idx2char.get(i, "?") for i in ids])
